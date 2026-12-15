import copy

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import QwenSparseAttention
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


def _qsa_reference(
    layer: QwenSparseAttention,
    fp32_layer: QwenSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    num_blocks_budget: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, _ = x.shape
    device = x.device
    first = torch.tensor([0, *lengths], device=device).cumsum(0)[:-1].tolist()
    block_starts_list = [f + 4 * torch.arange(n // 4, device=device) for f, n in zip(first, lengths, strict=True)]
    starts = (
        torch.cat(block_starts_list)
        if any(n >= 4 for n in lengths)
        else torch.empty(0, device=device, dtype=torch.long)
    )

    dtype = layer.indexer.q_proj.weight.dtype
    with torch.no_grad():
        from d9d.nn.attention.sparse.microblocks import Microblocks

        varlen = None if len(lengths) == 1 else build_varlen(lengths, device=device)
        layout = Microblocks.build(seq, device, varlen)
        iq_sel, ik_sel = layer.indexer(x.detach().to(dtype), (rope[0].to(dtype), rope[1].to(dtype)), layout)
        sel_scores = F.relu(torch.einsum("bthd,bkd->bthk", iq_sel.float(), ik_sel.float())).sum(dim=2)

    owner = (
        torch.cat([torch.full((n // 4,), i, device=device) for i, n in enumerate(lengths)])
        if starts.numel() > 0
        else torch.empty(0, device=device, dtype=torch.long)
    )
    document = torch.cat([torch.full((n,), i, device=device) for i, n in enumerate(lengths)])
    pos = torch.arange(seq, device=device)
    begin = torch.tensor(first, device=device)[document]
    closed = (pos - begin + 1) // 4
    visible = (owner[None, :] == document[:, None]) & (starts[None, :] + 3 <= pos[:, None])

    if num_blocks_budget is None or starts.numel() == 0:
        chosen = visible.unsqueeze(0).expand(batch, -1, -1)
    else:
        masked = sel_scores.masked_fill(~visible.unsqueeze(0), -torch.inf)
        top = masked.topk(min(num_blocks_budget, starts.numel()), dim=-1).indices
        chosen = torch.zeros_like(masked, dtype=torch.bool).scatter_(-1, top, True) & visible.unsqueeze(0)

    tokens = torch.zeros(batch, seq, seq, device=device, dtype=torch.bool)
    if starts.numel() > 0:
        block_tokens = (starts[:, None] + torch.arange(4, device=device)).flatten()
        tokens[..., block_tokens] = chosen.repeat_interleave(4, dim=-1)
    tail = (pos[None, :] >= (begin + 4 * closed)[:, None]) & (pos[None, :] <= pos[:, None])
    tokens = tokens | tail.unsqueeze(0)

    q, k, v = fp32_layer.projections(x.float(), (rope[0].float(), rope[1].float()))
    groups = q.shape[2] // k.shape[2]
    k_rep = k.repeat_interleave(groups, dim=2)
    v_rep = v.repeat_interleave(groups, dim=2)
    logits = torch.einsum("bthd,bshd->bhts", q, k_rep) * (q.shape[-1] ** -0.5)
    probs = logits.masked_fill(~tokens[:, None], -torch.inf).softmax(dim=-1)
    out = torch.einsum("bhts,bshd->bthd", probs, v_rep).flatten(2)
    if fp32_layer.gate_proj is not None:
        out = out * torch.sigmoid(fp32_layer.gate_proj(x.float()))
    out = fp32_layer.o_proj(out)

    if starts.numel() == 0:
        return out, fp32_layer.indexer.q_proj.weight.flatten()[:0].sum()

    block_tokens = (starts[:, None] + torch.arange(4, device=device)).flatten()
    with torch.no_grad():
        pooled = probs.mean(dim=1)[..., block_tokens].unflatten(-1, (-1, 4)).amax(dim=-1).masked_fill(~chosen, 0.0)
        denom = pooled.sum(dim=-1, keepdim=True)
        target = pooled / denom.where(denom > 0.0, 1.0)
    iq_fp32, ik_fp32 = fp32_layer.indexer(x.detach().float(), (rope[0].float(), rope[1].float()), layout)
    student = F.relu(torch.einsum("bthd,bkd->bthk", iq_fp32, ik_fp32)).sum(dim=2).masked_fill(~chosen, -torch.inf)
    empty = ~chosen.any(dim=-1, keepdim=True)
    log_p = student.masked_fill(empty, 0.0).log_softmax(dim=-1).masked_fill(target.eq(0), 0.0)
    kl = (torch.special.xlogy(target, target) - target * log_p).sum() / (batch * seq)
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
def test_qsa_matches_reference(style: RotaryEmbeddingStyle, lengths: list[int], budget: int) -> None:
    dtype = torch.bfloat16
    with torch_seed(42):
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
        seq = sum(lengths)
        x = torch.randn(1, seq, 48, device="cuda", dtype=dtype, requires_grad=True)
        x_ref = x.detach().float().requires_grad_()
        rope = _make_rope(1, seq, 8, style, dtype)
        varlen = None if len(lengths) == 1 else build_varlen(lengths, device="cuda")

    res = layer(x, rope, varlen, return_indexer_loss=True)
    assert res.indexer_loss is not None
    warm = layer.indexer_loss(x, rope, varlen)

    ref_out, ref_kl = _qsa_reference(layer, ref_layer, x_ref, rope, lengths, budget // 4)
    _, ref_warm = _qsa_reference(layer, ref_layer, x_ref.detach(), rope, lengths, None)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(warm, ref_warm, atol=3e-2, rtol=3e-2)

    grad_out = torch.randn_like(res.output)
    attn_params = [x, *layer.projections.parameters(), *layer.o_proj.parameters()]
    if layer.gate_proj is not None:
        attn_params.extend(layer.gate_proj.parameters())
    ref_attn_params = [x_ref, *ref_layer.projections.parameters(), *ref_layer.o_proj.parameters()]
    if ref_layer.gate_proj is not None:
        ref_attn_params.extend(ref_layer.gate_proj.parameters())

    grad_tol = grad_tolerance_for(dtype)
    actual_attn = torch.autograd.grad((res.output.float() * grad_out.float()).sum(), attn_params)
    expected_attn = torch.autograd.grad((ref_out * grad_out.float()).sum(), ref_attn_params)
    for got, want in zip(actual_attn, expected_attn, strict=True):
        assert_angle_and_norm_close(got, want, tol=grad_tol)

    idx_params = list(layer.indexer.parameters())
    ref_idx_params = list(ref_layer.indexer.parameters())
    for loss, loss_ref in ((res.indexer_loss, ref_kl), (warm, ref_warm)):
        actual_idx = torch.autograd.grad(loss, idx_params, allow_unused=True)
        expected_idx = torch.autograd.grad(loss_ref, ref_idx_params, allow_unused=True)
        for got, want in zip(actual_idx, expected_idx, strict=True):
            if want is None or not want.any():
                assert got is None or not got.any()
            else:
                assert_angle_and_norm_close(got, want, tol=grad_tol)


@pytest.mark.local
def test_qsa_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        QwenSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, token_budget=6)
    with pytest.raises(ValueError, match="must be positive"):
        QwenSparseAttention(32, 4, 2, 0, RotaryEmbeddingStyle.HALF, token_budget=8)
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
