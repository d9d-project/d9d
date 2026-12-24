import copy

import pytest
import torch
from d9d.nn.attention import (
    GroupedQuerySparseAttention,
    LightningIndexer,
    MultiHeadLatentSparseAttention,
)
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb

from d9d_dev.nn.attention.sparse.reference_impl import reference_dsa_forward
from d9d_dev.nn.helper import build_varlen, grad_tolerance_for, sdpa_tolerance_for, torch_seed
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.tolerances import GradTolerance


def _make_rope(
    batch: int,
    seq: int,
    dim: int,
    style: RotaryEmbeddingStyle,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(10000, dim, seq, torch.device(device), dtype, style)
    return cos.unsqueeze(0).expand(batch, -1, -1).contiguous(), sin.unsqueeze(0).expand(batch, -1, -1).contiguous()


@pytest.mark.local
@pytest.mark.parametrize("style", [RotaryEmbeddingStyle.HALF, RotaryEmbeddingStyle.INTERLEAVED])
@pytest.mark.parametrize("top_k", [6, 32])
@pytest.mark.parametrize("packed", [False, True])
def test_gqa_dsa_matches_reference(style: RotaryEmbeddingStyle, top_k: int, packed: bool) -> None:
    dtype = torch.bfloat16
    device = "cuda"
    with torch_seed(42):
        layer = GroupedQuerySparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            index_n_heads=4,
            index_head_dim=16,
            index_top_k=top_k,
            qk_norm_eps=1e-6,
            rope_style=style,
            rope_dim=8,
            enable_output_gate=True,
        ).to(device=device, dtype=dtype)
        layer.reset_parameters()
        ref_layer = copy.deepcopy(layer).float()

        lengths = [9, 15] if packed else [24]
        batch = 1 if packed else 2
        seq = sum(lengths)
        x = torch.randn(batch, seq, 64, device=device, dtype=dtype, requires_grad=True)
        x_ref = x.detach().float().requires_grad_()
        rope = _make_rope(batch, seq, 8, style, device, dtype)
        rope_ref = (rope[0].float(), rope[1].float())
        varlen = build_varlen(lengths, device=device) if packed else None

    with torch.no_grad():
        selected = layer.indexer.route(
            x.detach(), x.detach(), (rope[0].detach(), rope[1].detach()), varlen, need_state=False
        ).indices

    res = layer(x, rope, varlen, return_indexer_loss=True)
    ref_out, ref_kl = reference_dsa_forward(ref_layer, x_ref, rope_ref, varlen, selected_indices=selected)

    assert res.indexer_loss is not None
    grad_out = torch.randn_like(res.output)
    ((res.output.float() * grad_out.float()).sum() + res.indexer_loss).backward()
    ((ref_out * grad_out.float()).sum() + ref_kl).backward()

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)

    grad_tol = grad_tolerance_for(dtype)
    # ReLU(q . k) in bf16 can flip near-zero signs across the kink; allow slightly wider angle for indexer grads.
    idx_tol = GradTolerance(tol_angle=2e-2, tol_norm_rel=grad_tol.tol_norm_rel, tol_norm_abs=grad_tol.tol_norm_abs)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    for (name, p), (_, p_ref) in zip(layer.named_parameters(), ref_layer.named_parameters(), strict=True):
        assert p.grad is not None
        assert p_ref.grad is not None
        param_tol = idx_tol if name.startswith("indexer.") else grad_tol
        assert_angle_and_norm_close(p.grad, p_ref.grad, tol=param_tol, name=name)


@pytest.mark.local
@pytest.mark.parametrize("absorb", [False, True])
@pytest.mark.parametrize("q_lora_rank", [24, None])
@pytest.mark.parametrize("packed", [False, True])
def test_mla_dsa_matches_reference(absorb: bool, q_lora_rank: int | None, packed: bool) -> None:
    dtype = torch.bfloat16
    device = "cuda"
    with torch_seed(17):
        layer = MultiHeadLatentSparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=1e-6,
            index_n_heads=4,
            index_head_dim=16,
            index_top_k=6,
            rope_style=RotaryEmbeddingStyle.INTERLEAVED,
            absorb_kv_projection=absorb,
        ).to(device=device, dtype=dtype)
        layer.reset_parameters()
        ref_layer = copy.deepcopy(layer).float()

        lengths = [10, 14] if packed else [20]
        batch = 1 if packed else 2
        seq = sum(lengths)
        x = torch.randn(batch, seq, 64, device=device, dtype=dtype, requires_grad=True)
        x_ref = x.detach().float().requires_grad_()
        rope = _make_rope(batch, seq, 8, RotaryEmbeddingStyle.INTERLEAVED, device, dtype)
        rope_ref = (rope[0].float(), rope[1].float())
        varlen = build_varlen(lengths, device=device) if packed else None

    with torch.no_grad():
        rope_det = (rope[0].detach(), rope[1].detach())
        q_lat = layer.projections(x.detach(), rope_det, absorb=False).query_latent
        selected = layer.indexer.route(x.detach(), q_lat, rope_det, varlen, need_state=False).indices

    res = layer(x, rope, varlen, return_indexer_loss=True)
    ref_out, ref_kl = reference_dsa_forward(ref_layer, x_ref, rope_ref, varlen, selected_indices=selected)

    assert res.indexer_loss is not None
    grad_out = torch.randn_like(res.output)
    ((res.output.float() * grad_out.float()).sum() + res.indexer_loss).backward()
    ((ref_out * grad_out.float()).sum() + ref_kl).backward()

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)

    grad_tol = grad_tolerance_for(dtype)
    idx_tol = GradTolerance(tol_angle=2e-2, tol_norm_rel=grad_tol.tol_norm_rel, tol_norm_abs=grad_tol.tol_norm_abs)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    for (name, p), (_, p_ref) in zip(layer.named_parameters(), ref_layer.named_parameters(), strict=True):
        assert p.grad is not None
        assert p_ref.grad is not None
        param_tol = idx_tol if name.startswith("indexer.") else grad_tol
        assert_angle_and_norm_close(p.grad, p_ref.grad, tol=param_tol, name=name)


@pytest.mark.local
def test_lightning_indexer_routes_within_causal_document_prefix() -> None:
    style = RotaryEmbeddingStyle.HALF
    indexer = LightningIndexer(
        hidden_size=4, num_heads=1, head_dim=4, top_k=2, rope_style=style, rope_dim=0, query_width=1
    ).cuda()
    torch.nn.init.eye_(indexer.q_proj.weight)
    torch.nn.init.eye_(indexer.k_proj.weight)
    torch.nn.init.eye_(indexer.weights_proj.weight)

    # Each query reads the first key coordinate, which stays ordered by rank after LayerNorm.
    rank = torch.tensor([3.0, 1.0, 2.0, 1.0, 4.0, 2.0, 3.0], device="cuda")
    ones = torch.ones_like(rank)
    x = torch.stack((rank, -rank, ones, -ones), dim=-1).unsqueeze(0)
    queries = torch.ones(1, 7, 1, device="cuda")
    rope = _make_rope(1, 7, 4, style, "cuda", torch.float32)
    varlen = build_varlen([3, 4], device="cuda")

    routing = indexer.route(x, queries, rope, varlen, need_state=False)
    expected = torch.tensor(
        [[[-1, 0], [0, 1], [0, 2], [-1, 3], [3, 4], [4, 5], [4, 6]]], device="cuda", dtype=torch.int32
    )
    assert routing.indices is not None
    assert torch.equal(routing.indices.sort(dim=-1).values, expected)


@pytest.mark.local
@pytest.mark.parametrize("q_lora_rank", [16, None])
def test_dsa_gradient_isolation_and_warmup(q_lora_rank: int | None) -> None:
    with torch_seed(99):
        layer = MultiHeadLatentSparseAttention(
            hidden_size=48,
            num_attention_heads=4,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            kv_lora_rank=16,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=1e-6,
            index_n_heads=2,
            index_head_dim=16,
            index_top_k=4,
            rope_style=RotaryEmbeddingStyle.HALF,
            sdpa_backend=EagerSdpaBackendConfig(),
        ).cuda()
        layer.reset_parameters()
        ref = copy.deepcopy(layer)
        x = torch.randn(2, 12, 48, device="cuda", requires_grad=True)
        rope = _make_rope(2, 12, 8, RotaryEmbeddingStyle.HALF, "cuda", torch.float32)

    # Indexer warm-up updates ONLY indexer parameters.
    warmup_kl = layer.indexer_loss(x, rope)
    _, ref_kl = reference_dsa_forward(ref, x.detach(), rope, warmup=True)
    torch.testing.assert_close(warmup_kl, ref_kl)
    warmup_kl.backward()
    assert x.grad is None
    assert all(p.grad is None for p in layer.projections.parameters())
    assert all(p.grad is None for p in layer.o_proj.parameters())
    assert all(p.grad is not None for p in layer.indexer.parameters())

    layer.zero_grad()

    # Main output loss updates ONLY attention parameters and input x (NOT indexer).
    res = layer(x, rope, return_indexer_loss=False)
    assert res.indexer_loss is None
    res.output.sum().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in layer.projections.parameters())
    assert all(p.grad is None for p in layer.indexer.parameters())


@pytest.mark.local
def test_dsa_validation_errors() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        LightningIndexer(
            hidden_size=32, num_heads=2, head_dim=16, top_k=4, rope_style=RotaryEmbeddingStyle.HALF, query_width=0
        )
    with pytest.raises(ValueError, match="rope_dim"):
        LightningIndexer(
            hidden_size=32, num_heads=2, head_dim=16, top_k=4, rope_style=RotaryEmbeddingStyle.HALF, rope_dim=5
        )
    with pytest.raises(ValueError, match="rope_dim"):
        LightningIndexer(
            hidden_size=32, num_heads=2, head_dim=16, top_k=4, rope_style=RotaryEmbeddingStyle.HALF, rope_dim=20
        )
