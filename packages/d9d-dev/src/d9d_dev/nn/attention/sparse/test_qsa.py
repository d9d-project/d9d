import copy

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import QwenBlockIndexer, QwenSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.parallel import parallelize_hsdp

from d9d_dev.nn.helper import (
    build_varlen,
    check_grad_distance_all_local_dist,
    copy_params_local_to_dist,
    grad_tolerance_for,
    sdpa_tolerance_for,
    sync_grads_manually,
    torch_seed,
)
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.distributed import shard_batch_dim


def _make_rope(
    batch: int, seq: int, dim: int, style: RotaryEmbeddingStyle, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(10000, dim, seq, torch.device("cuda"), dtype, style)
    return cos.unsqueeze(0).expand(batch, -1, -1).contiguous(), sin.unsqueeze(0).expand(batch, -1, -1).contiguous()


def _block_scores(
    indexer: QwenBlockIndexer,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    block_tokens: torch.Tensor,
) -> torch.Tensor:
    if block_tokens.numel() == 0:
        return x.new_empty((*x.shape[:2], 0))

    dtype = indexer.q_proj.weight.dtype
    x = x.detach().to(dtype)
    cos, sin = (embedding.to(dtype) for embedding in rope)
    rotary_dim = cos.shape[-1]
    head_dim = indexer.k_proj.out_features

    queries = indexer.q_norm(indexer.q_proj(x).unflatten(-1, (-1, head_dim)))
    token_keys = indexer.k_proj(x)
    keys = indexer.k_norm(token_keys[:, block_tokens].float().mean(dim=2).to(dtype)).unsqueeze(2)

    starts = block_tokens[:, 0]
    q_rot = indexer.rope.rotate(queries[..., :rotary_dim], cos, sin)
    k_rot = indexer.rope.rotate(keys[..., :rotary_dim], cos[:, starts], sin[:, starts])
    queries = torch.cat([q_rot, queries[..., rotary_dim:]], dim=-1)
    keys = torch.cat([k_rot, keys[..., rotary_dim:]], dim=-1).squeeze(2)
    return torch.einsum("bthd,bkd->bthk", queries.float(), keys.float()).relu().sum(dim=2)


def _qsa_reference(
    layer: QwenSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    num_blocks_budget: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, _ = x.shape
    device = x.device
    starts = []
    doc_starts = []
    offset = 0
    for length in lengths:
        starts.extend(range(offset, offset + length - 3, 4))
        doc_starts.extend([offset] * length)
        offset += length

    positions = torch.arange(seq, device=device)
    begin = torch.tensor(doc_starts, device=device)
    block_starts = torch.tensor(starts, device=device, dtype=torch.long)
    block_tokens = block_starts[:, None] + torch.arange(4, device=device)
    visible = (block_starts[None, :] >= begin[:, None]) & (block_starts[None, :] + 3 <= positions[:, None])
    chosen = visible.unsqueeze(0).expand(batch, -1, -1)
    scores = _block_scores(layer.indexer, x, rope, block_tokens)
    if num_blocks_budget is not None and len(starts) > num_blocks_budget:
        ranking = scores.detach().masked_fill(~chosen, -torch.inf)
        top = ranking.topk(num_blocks_budget, sorted=False).indices
        chosen = chosen & torch.zeros_like(chosen).scatter_(-1, top, True)

    # Each query also sees the unfinished block up to its own position.
    tail_start = begin + 4 * ((positions - begin + 1) // 4)
    tail = (positions[None, :] >= tail_start[:, None]) & (positions[None, :] <= positions[:, None])
    tokens = tail.expand(batch, -1, -1).clone()
    tokens[..., block_tokens.flatten()] |= chosen.repeat_interleave(4, dim=-1)

    q, k, v = layer.projections(x.float(), (rope[0].float(), rope[1].float()))
    groups = q.shape[2] // k.shape[2]
    k_rep = k.repeat_interleave(groups, dim=2)
    v_rep = v.repeat_interleave(groups, dim=2)
    logits = torch.einsum("bthd,bshd->bhts", q, k_rep) * (q.shape[-1] ** -0.5)
    probs = logits.masked_fill(~tokens[:, None], -torch.inf).softmax(dim=-1)
    out = torch.einsum("bhts,bshd->bthd", probs, v_rep).flatten(2)
    if layer.gate_proj is not None:
        out = out * torch.sigmoid(layer.gate_proj(x.float()))
    out = layer.o_proj(out)

    if not starts:
        return out, x.new_zeros(())

    with torch.no_grad():
        block_probs = probs.mean(dim=1)[..., block_tokens].amax(dim=-1).masked_fill(~chosen, 0.0)
        mass = block_probs.sum(dim=-1, keepdim=True)
        target = block_probs / mass.where(mass > 0, 1.0)

    scores = scores.masked_fill(~chosen, -torch.inf)
    empty = ~chosen.any(dim=-1, keepdim=True)
    log_probs = scores.masked_fill(empty, 0.0).log_softmax(dim=-1)
    kl = F.kl_div(log_probs.masked_fill(~chosen, 0.0), target, reduction="sum") / (batch * seq)
    return out, kl


@pytest.mark.local
@pytest.mark.parametrize("style", [RotaryEmbeddingStyle.HALF, RotaryEmbeddingStyle.INTERLEAVED])
@pytest.mark.parametrize(
    ("lengths", "budget"),
    [
        pytest.param([5, 2, 20], 8, id="packed-mixed"),
        pytest.param([2, 2, 3], 8, id="short-no-blocks"),
        pytest.param([37], 16, id="single-doc"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qsa_matches_reference(
    style: RotaryEmbeddingStyle, lengths: list[int], budget: int, dtype: torch.dtype
) -> None:
    layer = (
        QwenSparseAttention(
            hidden_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_style=style,
            rope_dim=8,
            index_n_heads=4,
            index_head_dim=16,
            token_budget=budget,
            qk_norm_eps=1e-6,
        )
        .cuda()
        .to(dtype)
    )
    layer.reset_parameters()
    ref_layer = copy.deepcopy(layer).float()
    # Match projection rounding before ReLU and top-k. Compute scores, attention and KL in fp32.
    ref_layer.indexer.to(dtype)
    seq = sum(lengths)
    x = torch.randn(1, seq, 48, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().float().requires_grad_()
    rope = _make_rope(1, seq, 8, style, dtype)
    varlen = None if len(lengths) == 1 else build_varlen(lengths, device="cuda")

    res = layer(x, rope, varlen, return_indexer_loss=True)
    assert res.indexer_loss is not None
    warm = layer.indexer_loss(x, rope, varlen)

    ref_out, ref_kl = _qsa_reference(ref_layer, x_ref, rope, lengths, budget // 4)
    _, ref_warm = _qsa_reference(ref_layer, x_ref.detach(), rope, lengths, None)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(warm, ref_warm, atol=tol.atol, rtol=tol.rtol)

    grad_out = torch.randn_like(res.output)
    res.output.backward(grad_out)
    ref_out.backward(grad_out.float())

    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    ref_params = dict(ref_layer.named_parameters())
    for name, param in layer.named_parameters():
        if name.startswith("indexer."):
            assert param.grad is None, name
            continue
        assert param.grad is not None, name
        assert ref_params[name].grad is not None, name
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=grad_tol, name=name)

    idx_params = dict(layer.indexer.named_parameters())
    ref_idx_params = tuple(ref_layer.indexer.parameters())
    for loss, loss_ref in ((res.indexer_loss, ref_kl), (warm, ref_warm)):
        actual_idx = torch.autograd.grad(loss, tuple(idx_params.values()))
        if max(lengths) < 4:
            # Every rank must contribute a gradient even when it has no complete blocks.
            assert torch.equal(loss, torch.zeros_like(loss))
            for name, grad in zip(idx_params, actual_idx, strict=True):
                assert torch.equal(grad, torch.zeros_like(grad)), name
            continue
        expected_idx = torch.autograd.grad(loss_ref, ref_idx_params)
        for name, got, want in zip(idx_params, actual_idx, expected_idx, strict=True):
            assert_angle_and_norm_close(got, want, tol=grad_tol, name=name)


@pytest.mark.local
def test_qsa_routes_complete_blocks_and_causal_tail() -> None:
    style = RotaryEmbeddingStyle.HALF
    indexer = QwenBlockIndexer(
        hidden_size=2, num_heads=1, head_dim=2, num_blocks_budget=1, rope_style=style, rope_dim=0
    ).cuda()
    indexer.reset_parameters()
    torch.nn.init.eye_(indexer.k_proj.weight)
    with torch.no_grad():
        indexer.q_proj.weight.copy_(torch.tensor([[0.0, 1.0], [0.0, 0.0]]))

    # Every query ranks blocks by their mean first coordinate. The second document has means 1, 3, 2.
    rank = torch.tensor([8.0] * 5 + [10, -2, -2, -2] + [0, 6, 6, 0] + [2] * 4 + [9], device="cuda")
    x = torch.stack((rank, torch.ones_like(rank)), dim=-1).unsqueeze(0)
    rope = _make_rope(1, 18, 2, style, torch.float32)
    routing = indexer.route(x, rope, build_varlen([5, 13], device="cuda"), need_state=False)
    expected = torch.tensor(
        [
            [-1, -1, -1, -1, 5, -1, -1],
            [5, 6, 7, 8, -1, -1, -1],
            [9, 10, 11, 12, -1, -1, -1],
            [9, 10, 11, 12, 17, -1, -1],
        ],
        device="cuda",
        dtype=torch.int32,
    )
    assert routing.indices is not None
    assert torch.equal(routing.indices[0, [5, 8, 12, 17]], expected)


@pytest.mark.local
def test_qsa_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        QwenSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, token_budget=6)
    with pytest.raises(ValueError, match="must be positive"):
        QwenSparseAttention(32, 4, 2, 0, RotaryEmbeddingStyle.HALF, token_budget=8)
    with pytest.raises(ValueError, match="rope_dim"):
        QwenSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, rope_dim=0, token_budget=8)
    with pytest.raises(ValueError, match="rope_dim"):
        QwenSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, rope_dim=10, index_head_dim=8, token_budget=8)


@pytest.mark.distributed
def test_qsa_sharded_training(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    def _build() -> QwenSparseAttention:
        layer = (
            QwenSparseAttention(
                hidden_size=64,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=16,
                rope_style=RotaryEmbeddingStyle.HALF,
                rope_dim=8,
                index_n_heads=4,
                index_head_dim=16,
                token_budget=16,
                qk_norm_eps=1e-6,
            )
            .cuda()
            .to(torch.bfloat16)
        )
        layer.reset_parameters()
        return layer

    with torch_seed(42):
        ref = _build()
        sharded = _build()
        x_global = torch.randn(8, 28, 64, device="cuda", dtype=torch.bfloat16)
        cos_g, sin_g = _make_rope(8, 28, 8, RotaryEmbeddingStyle.HALF, torch.bfloat16)

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()
    rope_local = (shard_batch_dim(cos_g, ctx), shard_batch_dim(sin_g, ctx))

    res_ref = ref(x_ref, (cos_g, sin_g), return_indexer_loss=True)
    res_local = sharded(x_local, rope_local, return_indexer_loss=True)
    assert res_ref.indexer_loss is not None
    assert res_local.indexer_loss is not None

    (res_ref.output.float().sum() / x_global.numel() + res_ref.indexer_loss).backward()
    (res_local.output.float().sum() / x_global.numel() + res_local.indexer_loss / 8.0).backward()

    torch.testing.assert_close(res_local.output, shard_batch_dim(res_ref.output, ctx))
    torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
