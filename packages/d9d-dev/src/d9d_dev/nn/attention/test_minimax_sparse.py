import copy

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import MiniMaxSparseAttention
from d9d.nn.attention.minimax_blocks import MiniMaxBlocks
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel_dev.compare import ROW_RTOL, assert_rows_close
from torch.distributed.fsdp import fully_shard
from torch.testing import assert_close

from d9d_dev.nn.attention.minimax_reference import minimax_reference
from d9d_dev.nn.helper import build_varlen, grad_tolerance_for, kl_tolerance_for
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close

_HIDDEN = 32


def _build(heads, kv_heads, head_dim, index_dim, block, count, device, dtype) -> MiniMaxSparseAttention:
    layer = MiniMaxSparseAttention(
        _HIDDEN,
        heads,
        kv_heads,
        head_dim,
        RotaryEmbeddingStyle.HALF,
        index_head_dim=index_dim,
        block_size=block,
        num_blocks=count,
        rope_dim=16,
        qk_norm_eps=1e-6,
    ).to(device, dtype)
    layer.reset_parameters()
    return layer


def _inputs(lengths, device, dtype):
    seq = sum(lengths)
    x = torch.randn(1, seq, _HIDDEN, device=device, dtype=dtype, requires_grad=True)
    cos, sin = prepare_rotary_cos_sin_emb(10000, 16, seq, torch.device(device), dtype, RotaryEmbeddingStyle.HALF)
    varlen = None if len(lengths) == 1 else build_varlen(lengths, device)
    return x, (cos[None], sin[None]), varlen


_SMALL = (4, 2, 16, 16, 4, 2)
# MiniMax widths: 128-token blocks, four query heads per KV group, 128-dimensional heads. H100 runs the block kernels.
_MINIMAX = (8, 2, 128, 128, 128, 3)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "lengths", "dims"),
    [
        pytest.param("cpu", torch.float32, [5, 16], _SMALL, id="cpu-packed"),
        pytest.param("cpu", torch.float32, [3, 4], _SMALL, id="cpu-dense"),
        pytest.param("cuda", torch.bfloat16, [5, 16], _SMALL, id="cuda-packed"),
        pytest.param("cuda", torch.bfloat16, [37], _SMALL, id="cuda-one-row"),
        pytest.param("cuda", torch.bfloat16, [3, 4], (4, 2, 160, 16, 4, 2), id="cuda-dense-wide-heads"),
        pytest.param("cuda", torch.bfloat16, [200, 700], _MINIMAX, id="cuda-minimax-packed"),
        # One document routes each head through the block attention kernel of H100.
        pytest.param("cuda", torch.bfloat16, [900], _MINIMAX, id="cuda-minimax"),
    ],
)
@pytest.mark.parametrize("warmup", [False, True])
def test_minimax_sparse_attention(device, dtype, lengths, dims, warmup):
    layer = _build(*dims, device, dtype)
    fp32_layer = copy.deepcopy(layer).float()
    x, rope, varlen = _inputs(lengths, device, dtype)
    block, count = dims[4], dims[5]

    out, kl = layer(x, rope, varlen, return_indexer_loss=True, indexer_warmup=warmup)
    if not warmup:
        assert_rows_close(out, layer(x, rope, varlen), ROW_RTOL[dtype], row_dims=1)

    x_ref = x.detach().float().requires_grad_()
    dense = warmup or max(lengths) <= block * count
    expected, expected_kl = minimax_reference(layer, fp32_layer, x_ref, rope, lengths, block, count, dims[3], dense)
    assert_rows_close(out.float(), expected, ROW_RTOL[dtype], row_dims=1)
    kl_tolerance = kl_tolerance_for(dtype)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)

    tolerance = grad_tolerance_for(dtype)
    grad = torch.randn_like(out)
    attention = [x, *layer.attention.parameters()]
    actual = torch.autograd.grad((out.float() * grad).sum(), attention, retain_graph=True)
    wanted = torch.autograd.grad((expected * grad.float()).sum(), [x_ref, *fp32_layer.attention.parameters()])
    for got, want in zip(actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, tolerance)
    index = [layer.index_q_proj.weight, layer.index_k_proj.weight]
    actual = torch.autograd.grad(kl, index)
    wanted = torch.autograd.grad(expected_kl, [fp32_layer.index_q_proj.weight, fp32_layer.index_k_proj.weight])
    for got, want in zip(actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, tolerance)


@pytest.mark.local
@pytest.mark.parametrize("bad_batch", [True, False])
def test_minimax_block_metadata(bad_batch):
    q = torch.zeros(1, 259, 4, 128)
    k = q[:, :, :1]
    starts = torch.zeros(2 if bad_batch else 1, 259, 1, 1, dtype=torch.int32 if bad_batch else torch.float32)
    with pytest.raises(ValueError, match="MiniMax block indices"):
        MiniMaxBlocks(starts, 128).attend(q, k, k, 128**-0.5, None, AttentionWindow(None, 0))


@pytest.mark.distributed
@pytest.mark.parametrize("with_loss", [True, False])
def test_sharded_layer_with_different_document_counts(with_loss, dist_ctx_factory):
    # Ranks with different packed documents must run the same FSDP collectives.
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=8)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]
    # The seed fixture gives every rank the same weights and inputs.
    ref = _build(*_SMALL, "cuda", torch.bfloat16)
    layer = copy.deepcopy(ref)
    fully_shard(layer.index_q_proj, mesh=mesh)
    fully_shard(layer.index_k_proj, mesh=mesh)
    fully_shard(layer.attention, mesh=mesh, reshard_after_forward=True)
    fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    lengths = [5, 7, 8] if torch.distributed.get_rank() % 2 else [20]
    x, rope, varlen = _inputs(lengths, "cuda", torch.bfloat16)
    x = x.detach()
    for model in (ref, layer):
        if with_loss:
            y, kl = model(x, rope, varlen, return_indexer_loss=True)
            loss = y.mean(dtype=torch.float32) + kl
        else:
            loss = model(x, rope, varlen).mean(dtype=torch.float32)
        loss.backward()
    for baseline, sharded in zip(ref.parameters(), layer.parameters(), strict=True):
        if baseline.grad is None:
            assert sharded.grad is None
            continue
        grad = baseline.grad.float()
        torch.distributed.all_reduce(grad)
        assert_close(sharded.grad.full_tensor().float(), grad / ctx.world_size, rtol=0.02, atol=0.002)
