import copy

import pytest
import torch
from d9d.nn.attention import QwenSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel_dev.compare import ROW_RTOL, assert_rows_close
from torch.testing import assert_close

from d9d_dev.nn.attention.qsa.reference_impl import qsa_reference
from d9d_dev.nn.helper import build_varlen, grad_tolerance_for, kl_tolerance_for
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close

_HIDDEN = 32


def _build(heads, kv_heads, head_dim, rope, index_heads, index_dim, budget, device, dtype) -> QwenSparseAttention:
    layer = QwenSparseAttention(
        _HIDDEN,
        heads,
        kv_heads,
        head_dim,
        RotaryEmbeddingStyle.HALF,
        rope_dim=rope,
        index_n_heads=index_heads,
        index_head_dim=index_dim,
        token_budget=budget,
        qk_norm_eps=1e-6,
    ).to(device, dtype)
    layer.reset_parameters()
    return layer


def _inputs(lengths, rope, device, dtype):
    seq = sum(lengths)
    x = torch.randn(1, seq, _HIDDEN, device=device, dtype=dtype, requires_grad=True)
    cos, sin = prepare_rotary_cos_sin_emb(10000, rope, seq, torch.device(device), dtype, RotaryEmbeddingStyle.HALF)
    varlen = None if len(lengths) == 1 else build_varlen(lengths, device)
    return x, (cos[None], sin[None]), varlen


_SMALL = (4, 2, 16, 8, 4, 16)
# Groups of four 128-dimensional heads and the default budget of 512 blocks: on H100 the attention kernel hands
# its logits to the block KL.
_DEFAULT = (8, 2, 128, 64, 4, 128)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "lengths", "budget", "dims"),
    [
        pytest.param("cpu", torch.float32, [5, 2, 20], 8, _SMALL, id="cpu-packed"),
        pytest.param("cpu", torch.float32, [2, 2, 3], 8, _SMALL, id="cpu-short-documents"),
        pytest.param("cuda", torch.bfloat16, [5, 2, 20], 8, _SMALL, id="cuda-packed"),
        pytest.param("cuda", torch.bfloat16, [61], 16, _SMALL, id="cuda-one-row"),
        # 2401 tokens, not a multiple of eight, keep the selection off the dense SDPA path of H100.
        pytest.param("cuda", torch.bfloat16, [2401], 2048, _DEFAULT, id="cuda-default-budget"),
        pytest.param("cuda", torch.bfloat16, [300, 2400], 2048, _DEFAULT, id="cuda-default-budget-packed"),
    ],
)
def test_qsa(device, dtype, lengths, budget, dims):
    layer = _build(*dims, budget, device, dtype)
    fp32_layer = copy.deepcopy(layer).float()
    x, rope, varlen = _inputs(lengths, dims[3], device, dtype)

    out, kl = layer(x, rope, varlen, return_indexer_loss=True)
    assert_rows_close(out, layer(x, rope, varlen), ROW_RTOL[dtype], row_dims=1)
    warm = layer.indexer_loss(x, rope, varlen)

    x_ref = x.detach().float().requires_grad_()
    args = (x_ref, rope, lengths)
    expected, expected_kl = qsa_reference(layer, fp32_layer, *args, budget // 4, dims[4], dims[5])
    _, expected_warm = qsa_reference(layer, fp32_layer, *args, None, dims[4], dims[5])
    assert_rows_close(out.float(), expected, ROW_RTOL[dtype], row_dims=1)
    kl_tolerance = kl_tolerance_for(dtype)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    assert_close(warm, expected_warm, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)

    tolerance = grad_tolerance_for(dtype)
    grad = torch.randn_like(out)
    attention = [x, *layer.attention.parameters()]
    actual = torch.autograd.grad((out.float() * grad).sum(), attention)
    wanted = torch.autograd.grad((expected * grad.float()).sum(), [x_ref, *fp32_layer.attention.parameters()])
    for got, want in zip(actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, tolerance)
    index = [p for name, p in layer.named_parameters() if name.startswith("index_")]
    index_ref = [p for name, p in fp32_layer.named_parameters() if name.startswith("index_")]
    for loss, loss_ref in ((kl, expected_kl), (warm, expected_warm)):
        actual = torch.autograd.grad(loss, index, allow_unused=True)
        wanted = torch.autograd.grad(loss_ref, index_ref, allow_unused=True)
        for got, want in zip(actual, wanted, strict=True):
            if want is None or not want.any():
                # Documents without a complete block give the indexer no gradient.
                assert got is None or not got.any()
            else:
                assert_angle_and_norm_close(got, want, tolerance)


@pytest.mark.local
def test_qsa_indexer_warmup_long_document():
    # A long document splits the dense warm-up KL into query chunks.
    lengths, dims = [5000], _SMALL
    layer = _build(*dims, 64, "cuda", torch.bfloat16)
    fp32_layer = copy.deepcopy(layer).float()
    x, rope, varlen = _inputs(lengths, dims[3], "cuda", torch.bfloat16)
    warm = layer.indexer_loss(x, rope, varlen)
    _, expected = qsa_reference(layer, fp32_layer, x.detach().float(), rope, lengths, None, dims[4], dims[5])
    kl_tolerance = kl_tolerance_for(torch.bfloat16)
    assert_close(warm, expected, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
