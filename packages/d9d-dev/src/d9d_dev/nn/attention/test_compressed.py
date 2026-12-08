import copy

import pytest
import torch
from d9d.nn.attention import CompressedSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.nn.positional.rope_scaling import YarnRopeScaling
from d9d_kernel_dev.compare import ROW_RTOL, assert_rows_close
from torch.testing import assert_close

from d9d_dev.nn.attention.compressed_reference import compressed_reference
from d9d_dev.nn.helper import build_varlen, grad_tolerance_for, kl_tolerance_for
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "autocast"),
    [
        pytest.param("cpu", torch.float32, False, id="cpu"),
        pytest.param("cuda", torch.bfloat16, False, id="cuda-bf16"),
        pytest.param("cuda", torch.float32, True, id="cuda-autocast"),
    ],
)
@pytest.mark.parametrize(("ratio", "lengths"), [(4, [9, 40]), (128, [40, 2 * 128 + 37])])
def test_packed_documents_match_separate_rows(device, dtype, autocast, ratio, lengths):
    layer = CompressedSparseAttention(
        32, 4, 64, 32, 2, 16, compress_ratio=ratio, window_size=8, index_n_heads=2, index_head_dim=16, index_top_k=2
    ).to(device, dtype)
    layer.reset_parameters()
    seq = sum(lengths)
    x = torch.randn(1, seq, 32, device=device, dtype=dtype)
    cos, sin = prepare_rotary_cos_sin_emb(10000, 16, seq, torch.device(device), dtype, RotaryEmbeddingStyle.INTERLEAVED)
    rope = (cos[None], sin[None])
    params = [x.requires_grad_(), *layer.parameters()]

    with torch.autocast(device, torch.bfloat16, enabled=autocast):
        out, kl = layer(x, rope, build_varlen(lengths, device), return_indexer_loss=True)
        grad = torch.randn_like(out)
        packed_grads = torch.autograd.grad((out * grad).sum() + kl, params, allow_unused=True)
        outputs, losses, offset = [], [], 0
        for length in lengths:
            rows = slice(offset, offset + length)
            part, part_kl = layer(x[:, rows], tuple(t[:, rows] for t in rope), return_indexer_loss=True)
            outputs.append(part)
            losses.append(part_kl * length / seq)
            offset += length
    expected = torch.cat(outputs, 1)
    expected_kl = sum(losses)
    separate_grads = torch.autograd.grad((expected * grad).sum() + expected_kl, params, allow_unused=True)

    # A packed row is a batch of independent documents: the same outputs, KL and gradients.
    precision = torch.bfloat16 if autocast else dtype
    assert_rows_close(out.float(), expected.float(), ROW_RTOL[precision], row_dims=1)
    kl_tolerance = kl_tolerance_for(precision)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    tolerance = grad_tolerance_for(precision)
    for got, want in zip(packed_grads, separate_grads, strict=True):
        if want is None:
            assert got is None
        else:
            assert_angle_and_norm_close(got, want, tolerance)


_YARN = YarnRopeScaling(factor=16, beta_fast=32, beta_slow=1, original_max_position_embeddings=16)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "autocast"),
    [
        pytest.param("cpu", torch.float32, False, id="cpu"),
        pytest.param("cuda", torch.bfloat16, False, id="cuda-bf16"),
        pytest.param("cuda", torch.float32, True, id="cuda-autocast"),
    ],
)
@pytest.mark.parametrize(
    ("ratio", "lengths", "window", "head_dim", "rope_scaling"),
    [
        pytest.param(4, [9, 40], 8, 64, None, id="csa"),
        pytest.param(4, [61], 3, 512, None, id="csa-wide-heads"),
        pytest.param(128, [40, 2 * 128 + 37], 8, 64, None, id="hca"),
        # YaRN scales cos and sin. The scale must act on the logits only, not on the shared values.
        pytest.param(4, [9, 40], 8, 64, _YARN, id="csa-yarn"),
    ],
)
def test_matches_reference(device, dtype, autocast, ratio, lengths, window, head_dim, rope_scaling):
    # The indexer budget covers every compressed row, so the reference needs no selection.
    layer = CompressedSparseAttention(
        32,
        4,
        head_dim,
        32,
        2,
        16,
        compress_ratio=ratio,
        window_size=window,
        index_n_heads=2,
        index_head_dim=16,
        index_top_k=16,
    ).to(device, dtype)
    layer.reset_parameters()
    # Nonzero position biases and sinks, so that their gradients and effects show.
    with torch.no_grad():
        for parameter in (layer.sink, layer.compressor.position_bias):
            parameter.normal_()
    reference = copy.deepcopy(layer).float()
    seq = sum(lengths)
    x = torch.randn(1, seq, 32, device=device, dtype=dtype, requires_grad=True)
    style = RotaryEmbeddingStyle.INTERLEAVED
    rope = prepare_rotary_cos_sin_emb(10000, 16, seq, torch.device(device), dtype, style, rope_scaling)
    rope = tuple(t[None] for t in rope)

    with torch.autocast(device, torch.bfloat16, enabled=autocast):
        out, kl = layer(x, rope, build_varlen(lengths, device), return_indexer_loss=True)
    x_ref = x.detach().float().requires_grad_()
    expected, expected_kl = compressed_reference(reference, x_ref, tuple(t.float() for t in rope), lengths)

    precision = torch.bfloat16 if autocast else dtype
    assert_rows_close(out.float(), expected, ROW_RTOL[precision], row_dims=1)
    kl_tolerance = kl_tolerance_for(precision)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    grad = torch.randn_like(out)
    names = ["x", *(name for name, _ in layer.named_parameters())]
    actual = torch.autograd.grad((out.float() * grad).sum() + kl, [x, *layer.parameters()], allow_unused=True)
    wanted = torch.autograd.grad(
        (expected * grad.float()).sum() + expected_kl, [x_ref, *reference.parameters()], allow_unused=True
    )
    for name, got, want in zip(names, actual, wanted, strict=True):
        if want is None:
            assert got is None, name
        else:
            assert_angle_and_norm_close(got, want, grad_tolerance_for(precision), name=name)
