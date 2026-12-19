import pytest
import torch
from d9d_kernel.sparse_attention import selected_dots
from torch.testing import assert_close

from d9d_kernel_dev.sparse_attention.reference_impl import selected_dots_torch


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2
    return 3e-2, 1e-1


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("heads", "kv_heads", "head_dim", "per_kv_head"),
    [
        pytest.param(4, 1, 64, False, id="indexer-mqa"),
        pytest.param(8, 2, 64, True, id="gqa-per-kv-idx"),
        pytest.param(16, 1, 576, False, id="absorbed-mla-teacher"),
    ],
)
def test_selected_dots_matches_reference(
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    per_kv_head: bool,
) -> None:
    torch.manual_seed(42)
    batch, seq_q, seq_k, count = 2, 19, 31, 13
    q = torch.randn(batch, seq_q, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq_k, kv_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    idx_shape = (batch, seq_q, kv_heads, count) if per_kv_head else (batch, seq_q, count)
    idx = torch.randint(-3, seq_k + 2, idx_shape, device="cuda", dtype=torch.int32)
    idx[:, 0, ...] = -1
    grad_scores = torch.randn(batch, seq_q, heads, count, device="cuda", dtype=torch.float32)

    q_ref = q.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()

    out = selected_dots(q, k, idx)
    out.backward(grad_scores)

    out_ref = selected_dots_torch(q_ref, k_ref, idx)
    out_ref.backward(grad_scores)

    rtol, atol = _tolerances(dtype)
    assert out.dtype == torch.float32
    assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0]))
    assert_close(out, out_ref, rtol=rtol, atol=atol)
    assert_close(q.grad, q_ref.grad, rtol=rtol, atol=atol)
    assert_close(k.grad, k_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.local
def test_selected_dots_non_contiguous_and_empty() -> None:
    torch.manual_seed(3)
    q = torch.randn(1, 10, 4, 32, device="cuda", dtype=torch.bfloat16)[:, ::2].detach().requires_grad_()
    k = torch.randn(1, 12, 1, 32, device="cuda", dtype=torch.bfloat16)[:, ::2].detach().requires_grad_()
    idx = torch.randint(0, 6, (1, 5, 4), device="cuda", dtype=torch.int64)
    grad = torch.randn(1, 5, 4, 4, device="cuda", dtype=torch.float32)

    q_ref = q.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()

    out = selected_dots(q, k, idx)
    out.backward(grad)
    out_ref = selected_dots_torch(q_ref, k_ref, idx)
    out_ref.backward(grad)

    assert_close(out, out_ref, rtol=3e-2, atol=3e-2)
    assert_close(q.grad, q_ref.grad, rtol=3e-2, atol=3e-2)
    assert_close(k.grad, k_ref.grad, rtol=3e-2, atol=3e-2)

    empty_out = selected_dots(q[:, :0], k, idx[:, :0])
    assert empty_out.shape == (1, 0, 4, 4)


@pytest.mark.local
def test_selected_dots_validation_and_determinism() -> None:
    q = torch.randn(1, 4, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 6, 1, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.zeros(1, 4, 2, device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="CUDA"):
        selected_dots(q.cpu(), k.cpu(), idx.cpu())
    with pytest.raises(ValueError, match="same dtype"):
        selected_dots(q, k.float(), idx)
    with pytest.raises(ValueError, match="indices shape"):
        selected_dots(q, k, torch.zeros(1, 5, 2, device="cuda", dtype=torch.int32))

    out = selected_dots(q, k, idx)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="deterministic"):
            out.sum().backward()
    finally:
        torch.use_deterministic_algorithms(prev)
