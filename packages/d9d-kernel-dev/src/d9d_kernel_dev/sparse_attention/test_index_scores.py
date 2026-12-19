import pytest
import torch
from d9d_kernel.sparse_attention import block_max_scores, block_relu_scores, lightning_index_scores
from torch.testing import assert_close

from d9d_kernel_dev.sparse_attention.reference_impl import (
    block_max_scores_torch,
    block_relu_scores_torch,
    lightning_index_scores_torch,
)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2
    return 3e-2, 3e-2


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(("heads", "ratio"), [(4, 1), (32, 1), (4, 4)])
def test_lightning_index_scores_matches_reference(dtype: torch.dtype, heads: int, ratio: int) -> None:
    torch.manual_seed(42)
    batch, seq_q, dim = 2, 41, 64
    seq_k = seq_q // ratio
    q = torch.randn(batch, seq_q, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, seq_k, dim, device="cuda", dtype=dtype)
    w = torch.randn(batch, seq_q, heads, device="cuda", dtype=dtype)

    out = lightning_index_scores(q, k, w, start=7, rows=25, width=max(1, seq_k - 2), ratio=ratio)
    ref = lightning_index_scores_torch(q, k, w, start=7, rows=25, width=max(1, seq_k - 2), ratio=ratio)
    rtol, atol = _tolerances(dtype)
    assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.local
def test_lightning_index_scores_strided_and_nan_propagation() -> None:
    torch.manual_seed(5)
    q = torch.randn(1, 20, 4, 32, device="cuda", dtype=torch.bfloat16)[:, ::2]
    k = torch.randn(1, 20, 32, device="cuda", dtype=torch.bfloat16)[:, ::2]
    w = torch.ones(1, 20, 4, device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert not q.is_contiguous()
    assert_close(lightning_index_scores(q, k, w), lightning_index_scores_torch(q, k, w), rtol=3e-2, atol=3e-2)

    q_nan = q.contiguous()
    q_nan[0, 5, 0, 0] = float("nan")
    scores = lightning_index_scores(q_nan, k.contiguous(), w.contiguous())
    assert torch.isnan(scores[0, 5, :6]).all()
    assert torch.isneginf(scores[0, 5, 6:]).all()


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_block_relu_scores_matches_reference(dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    batch, seq_q, blocks, heads, dim = 2, 35, 19, 4, 64
    q = torch.randn(batch, seq_q, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, blocks, dim, device="cuda", dtype=dtype)
    lo = torch.randint(0, 4, (seq_q,), device="cuda", dtype=torch.int32)
    hi = (lo + torch.randint(0, blocks, (seq_q,), device="cuda", dtype=torch.int32)).clamp(max=blocks)

    out = block_relu_scores(q, k, lo, hi, start=5, rows=21, width=blocks - 2)
    ref = block_relu_scores_torch(q, k, lo, hi, start=5, rows=21, width=blocks - 2)
    rtol, atol = _tolerances(dtype)
    assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.local
def test_block_relu_scores_nan_propagation() -> None:
    q = torch.randn(1, 8, 4, 32, device="cuda", dtype=torch.float32)
    k = torch.randn(1, 4, 32, device="cuda", dtype=torch.float32)
    q[0, 4, 1, 0] = float("nan")
    lo = torch.zeros(8, device="cuda", dtype=torch.int32)
    hi = torch.full((8,), 3, device="cuda", dtype=torch.int32)
    scores = block_relu_scores(q, k, lo, hi)
    assert torch.isnan(scores[0, 4, :3]).all()
    assert torch.isneginf(scores[0, 4, 3:]).all()


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("block_size", [16, 48, 128])
def test_block_max_scores_matches_reference(dtype: torch.dtype, block_size: int) -> None:
    torch.manual_seed(42)
    batch, seq, heads, dim = 2, 180, 3, 64
    q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, seq, dim, device="cuda", dtype=dtype)

    out = block_max_scores(q, k, block_size, start=17, rows=140)
    ref = block_max_scores_torch(q, k, block_size, start=17, rows=140)
    rtol, atol = _tolerances(dtype)
    assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.local
def test_block_max_scores_nan_and_validation() -> None:
    q = torch.randn(1, 40, 2, 32, device="cuda", dtype=torch.float32)
    k = torch.randn(1, 40, 32, device="cuda", dtype=torch.float32)
    k[0, 3, 0] = float("nan")
    scores = block_max_scores(q, k, 16)
    assert torch.isneginf(scores[0, :16, :, 0]).all()
    assert torch.isnan(scores[0, 16:, :, 0]).all()

    with pytest.raises(ValueError, match="block_size"):
        block_max_scores(q, k, 0)
    with pytest.raises(ValueError, match="Query range"):
        block_max_scores(q, k, 16, start=35, rows=10)
    with pytest.raises(ValueError, match="ratio"):
        lightning_index_scores(q, k, torch.ones(1, 40, 2, device="cuda"), ratio=0)
    with pytest.raises(ValueError, match="int32 or int64"):
        block_relu_scores(q, k, torch.zeros(40, device="cuda"), torch.ones(40, device="cuda"))
