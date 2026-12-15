import copy

import pytest
import torch
import torch.distributed as dist
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import MiniMaxSparseAttention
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


def _make_rope(batch: int, seq: int, dim: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(10000, dim, seq, torch.device("cuda"), dtype, RotaryEmbeddingStyle.HALF)
    return cos.unsqueeze(0).expand(batch, -1, -1).contiguous(), sin.unsqueeze(0).expand(batch, -1, -1).contiguous()


def _minimax_reference(
    layer: MiniMaxSparseAttention,
    fp32_layer: MiniMaxSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    block_size: int,
    num_blocks: int,
    index_dim: int,
    dense: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, _ = x.shape
    device = x.device
    kv_heads = layer.indexer._kv_heads
    pos = torch.arange(seq, device=device)
    document = torch.cat([torch.full((n,), i, device=device) for i, n in enumerate(lengths)])
    begin = torch.tensor([0, *lengths], device=device).cumsum(0)[:-1][document]
    local = pos - begin
    causal = (pos[None, :] <= pos[:, None]) & (document[None, :] == document[:, None])

    if dense:
        tokens = causal.view(1, 1, seq, seq).expand(batch, kv_heads, -1, -1)
    else:
        dtype = layer.indexer.q_proj.weight.dtype
        with torch.no_grad():
            iq_sel, ik_sel = layer.indexer(x.detach().to(dtype))
            dots = torch.einsum("btgd,bsd->bgts", iq_sel.float(), ik_sel.float())
        key_block = local // block_size
        total_blocks = -(-max(lengths) // block_size)
        members = (document[None, None, :] == document[:, None, None]) & (
            key_block[None, None, :] == torch.arange(total_blocks, device=device)[None, :, None]
        )
        maxima = dots[..., None, :].masked_fill(~members, -torch.inf).amax(dim=-1)
        earlier = torch.arange(total_blocks, device=device)[None, :] < key_block[:, None]
        maxima = maxima.masked_fill(~earlier, -torch.inf)
        k_take = min(num_blocks - 1, total_blocks)
        if k_take > 0:
            top = maxima.topk(k_take, dim=-1)
            chosen = torch.zeros_like(maxima, dtype=torch.bool).scatter_(-1, top.indices, ~top.values.isneginf())
            tokens = chosen.gather(-1, key_block.expand(*chosen.shape[:-1], -1)) & causal
        else:
            tokens = torch.zeros(batch, kv_heads, seq, seq, device=device, dtype=torch.bool)
        same_block = (key_block[None, :] == key_block[:, None]) & causal
        tokens = tokens | same_block

    q, k, v = fp32_layer.projections(x.float(), (rope[0].float(), rope[1].float()))
    group = q.shape[2] // kv_heads
    q_g = q.unflatten(2, (kv_heads, group))
    logits = torch.einsum("btgnd,bsgd->bgnts", q_g, k) * (q.shape[-1] ** -0.5)
    probs = logits.masked_fill(~tokens[:, :, None], -torch.inf).softmax(dim=-1)
    out = torch.einsum("bgnts,bsgd->btgnd", probs, v).flatten(2)
    out = fp32_layer.o_proj(out)

    with torch.no_grad():
        target = probs.mean(dim=2)
    iq_fp32, ik_fp32 = fp32_layer.indexer(x.detach().float())
    student = torch.einsum("btgd,bsd->bgts", iq_fp32, ik_fp32) * (index_dim**-0.5)
    log_p = student.masked_fill(~tokens, -torch.inf).log_softmax(dim=-1)
    kl = (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum() / (
        batch * seq * kv_heads
    )
    return out, kl


@pytest.mark.local
@pytest.mark.parametrize(
    ("lengths", "block_size", "num_blocks"),
    [
        pytest.param([5, 16], 4, 2, id="packed-sparse"),
        pytest.param([3, 4], 4, 2, id="packed-dense"),
        pytest.param([37], 8, 3, id="single-sparse"),
    ],
)
@pytest.mark.parametrize("warmup", [False, True])
def test_minimax_matches_reference(lengths: list[int], block_size: int, num_blocks: int, warmup: bool) -> None:
    dtype = torch.bfloat16
    with torch_seed(42):
        layer = (
            MiniMaxSparseAttention(
                hidden_size=48,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=16,
                rope_style=RotaryEmbeddingStyle.HALF,
                index_head_dim=16,
                block_size=block_size,
                num_blocks=num_blocks,
                rope_dim=8,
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
        rope = _make_rope(1, seq, 8, dtype)
        varlen = None if len(lengths) == 1 else build_varlen(lengths, device="cuda")

    res = layer(x, rope, varlen, return_indexer_loss=True, indexer_warmup=warmup)
    assert res.indexer_loss is not None
    if not warmup:
        res_no_loss = layer(x, rope, varlen, return_indexer_loss=False)
        assert res_no_loss.indexer_loss is None
        torch.testing.assert_close(res.output, res_no_loss.output)

    dense = warmup or max(lengths) <= block_size * num_blocks
    ref_out, ref_kl = _minimax_reference(layer, ref_layer, x_ref, rope, lengths, block_size, num_blocks, 16, dense)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)

    grad_out = torch.randn_like(res.output)
    ((res.output.float() * grad_out.float()).sum() + res.indexer_loss).backward()
    ((ref_out * grad_out.float()).sum() + ref_kl).backward()

    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    for (name, p), (_, p_ref) in zip(layer.named_parameters(), ref_layer.named_parameters(), strict=True):
        assert p.grad is not None
        assert p_ref.grad is not None
        assert_angle_and_norm_close(p.grad, p_ref.grad, tol=grad_tol, name=name)


@pytest.mark.local
def test_minimax_validation_errors() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        MiniMaxSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, block_size=0)
    with pytest.raises(ValueError, match="must be positive"):
        MiniMaxSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, num_blocks=0)


@pytest.mark.distributed
@pytest.mark.parametrize("with_loss", [False, True])
def test_minimax_sharded_uneven_documents(dist_ctx_factory, with_loss: bool) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    def _build() -> MiniMaxSparseAttention:
        layer = (
            MiniMaxSparseAttention(
                hidden_size=48,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=16,
                rope_style=RotaryEmbeddingStyle.HALF,
                index_head_dim=16,
                block_size=4,
                num_blocks=2,
                rope_dim=8,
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
        x = torch.randn(1, 20, 48, device="cuda", dtype=torch.bfloat16)
        rope = _make_rope(1, 20, 8, torch.bfloat16)

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    # Even ranks run a single sparse 20-token doc; odd ranks run short dense docs [5, 7, 8] (<= 8).
    lengths = [5, 7, 8] if dist.get_rank() % 2 == 1 else [20]
    varlen = build_varlen(lengths, device="cuda")

    res_ref = ref(x, rope, varlen, return_indexer_loss=with_loss)
    res_dist = sharded(x, rope, varlen, return_indexer_loss=with_loss)
    loss_ref = res_ref.output.float().mean() + (res_ref.indexer_loss if with_loss else 0.0)
    loss_dist = res_dist.output.float().mean() + (res_dist.indexer_loss if with_loss else 0.0)
    loss_ref.backward()
    loss_dist.backward()

    # Sum baseline grads across all 8 ranks to match FSDP+HSDP summed gradients.
    for p in ref.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

    if with_loss:
        sync_grads_manually(sharded)
    else:
        sync_grads_manually(sharded.projections)
        sync_grads_manually(sharded.o_proj)

    check_grad_distance_all_local_dist(ref, sharded)
