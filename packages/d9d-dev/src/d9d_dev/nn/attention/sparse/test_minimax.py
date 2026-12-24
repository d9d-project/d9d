import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import MiniMaxBlockIndexer, MiniMaxSparseAttention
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
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    warmup: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq, _ = x.shape
    indexer = layer.indexer
    block_size = indexer.block_size
    index_dim = indexer.k_proj.out_features
    index_input = x.detach().to(indexer.q_proj.weight.dtype)
    queries = indexer.q_proj(index_input).unflatten(-1, (-1, index_dim))
    keys = indexer.k_proj(index_input)
    dots = torch.einsum("btgd,bsd->bgts", queries.float(), keys.float())
    kv_heads = queries.shape[2]

    # Rank complete blocks within each document. The current block is always causal.
    tokens = torch.zeros_like(dots, dtype=torch.bool)
    offset = 0
    for length in lengths:
        doc = slice(offset, offset + length)
        positions = torch.arange(length, device=x.device)
        causal = positions[:, None] >= positions[None, :]
        if warmup or length <= block_size * indexer.num_blocks:
            tokens[..., doc, doc] = causal
        else:
            blocks = positions // block_size
            scores = dots[..., doc, doc].detach()
            maxima = torch.stack([part.amax(dim=-1) for part in scores.split(block_size, dim=-1)], dim=-1)
            earlier = torch.arange(maxima.shape[-1], device=x.device) < blocks[:, None]
            top = maxima.masked_fill(~earlier, -torch.inf).topk(indexer.num_blocks - 1).indices
            chosen = torch.zeros_like(maxima, dtype=torch.bool).scatter_(-1, top, True) & earlier
            current = blocks[:, None] == blocks[None, :]
            tokens[..., doc, doc] = (chosen[..., blocks] | current) & causal
        offset += length

    q, k, v = layer.projections(x.float(), (rope[0].float(), rope[1].float()))
    group = q.shape[2] // kv_heads
    q_g = q.unflatten(2, (kv_heads, group))
    logits = torch.einsum("btgnd,bsgd->bgnts", q_g, k) * (q.shape[-1] ** -0.5)
    probs = logits.masked_fill(~tokens[:, :, None], -torch.inf).softmax(dim=-1)
    out = torch.einsum("bgnts,bsgd->btgnd", probs, v).flatten(2)
    out = layer.o_proj(out)

    target = probs.detach().mean(dim=2)
    student = dots * index_dim**-0.5
    log_probs = student.masked_fill(~tokens, -torch.inf).log_softmax(dim=-1)
    kl = F.kl_div(log_probs.masked_fill(~tokens, 0.0), target, reduction="sum") / (batch * seq * kv_heads)
    return out, kl


@pytest.mark.local
@pytest.mark.parametrize(
    ("lengths", "block_size", "num_blocks"),
    [
        pytest.param([5, 16], 4, 2, id="packed-sparse"),
        pytest.param([3, 4], 4, 2, id="packed-dense"),
        pytest.param([11], 4, 1, id="current-block-only"),
        pytest.param([37], 8, 3, id="single-sparse"),
    ],
)
@pytest.mark.parametrize("warmup", [False, True])
def test_minimax_matches_reference(lengths: list[int], block_size: int, num_blocks: int, warmup: bool) -> None:
    dtype = torch.bfloat16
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
    # Preserve projection rounding before top-k selection.
    ref_layer.indexer.to(dtype)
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

    ref_out, ref_kl = _minimax_reference(ref_layer, x_ref, rope, lengths, warmup)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)

    res.indexer_loss.backward()
    assert x.grad is None
    assert all(p.grad is None for p in layer.projections.parameters())
    assert all(p.grad is None for p in layer.o_proj.parameters())

    grad_out = torch.randn_like(res.output)
    res.output.backward(grad_out)
    ref_kl.backward()
    ref_out.backward(grad_out.float())

    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    ref_params = dict(ref_layer.named_parameters())
    for name, param in layer.named_parameters():
        assert param.grad is not None, name
        assert ref_params[name].grad is not None, name
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=grad_tol, name=name)


@pytest.mark.local
def test_minimax_routes_each_kv_group_within_its_document() -> None:
    indexer = MiniMaxBlockIndexer(hidden_size=2, num_key_value_heads=2, head_dim=1, block_size=2, num_blocks=2).cuda()
    # The first group selects the largest key and the second selects the smallest.
    with torch.no_grad():
        indexer.q_proj.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
        indexer.k_proj.weight.copy_(torch.tensor([[0.0, 1.0]]))
    keys = torch.tensor([100.0, -100, 0, 9, -2, 8, 7, 0, -7, 4], device="cuda")
    x = torch.stack((torch.ones_like(keys), keys), dim=-1).unsqueeze(0)

    routing = indexer.route(x, build_varlen([3, 7], device="cuda"), need_state=False)
    assert routing.indices is not None
    first = torch.tensor([[-1, -1, 3, -1], [-1, -1, 3, -1]], device="cuda", dtype=torch.int32)
    last = torch.tensor([[3, 4, 9, -1], [7, 8, 9, -1]], device="cuda", dtype=torch.int32)
    assert torch.equal(routing.indices[0, 3], first)
    assert torch.equal(routing.indices[0, -1], last)


@pytest.mark.local
def test_minimax_validation_errors() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        MiniMaxSparseAttention(32, 4, 2, 0, RotaryEmbeddingStyle.HALF)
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
