import pytest
import torch
from d9d_autograd.split_backward import GLOBAL_GRAD_CONTEXT, GradDirection
from d9d_kernel.sparse_attention import indexed_attention
from torch.testing import assert_close

from d9d_kernel_dev.sparse_attention.reference_impl import indexed_attention_torch
from d9d_kernel_dev.sparse_attention.tolerances import tolerances


def _random_indices(batch: int, seq_q: int, seq_k: int, count: int, kv_heads: int | None, device: str) -> torch.Tensor:
    shape = (batch, seq_q, count) if kv_heads is None else (batch, seq_q, kv_heads, count)
    idx = torch.randint(0, max(1, seq_k), shape, device=device, dtype=torch.int32)
    mask = torch.rand(shape, device=device) < 0.25
    idx = idx.masked_fill(mask, -1)
    if seq_q > 0:
        # Ensure at least one completely empty row to test zero-row stability.
        idx[:, 0, ...] = -1
    return idx


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("heads", "kv_heads", "head_dim", "v_head_dim", "per_kv_head"),
    [
        pytest.param(4, 4, 64, 64, False, id="mha"),
        pytest.param(8, 2, 64, 64, False, id="gqa-shared-idx"),
        pytest.param(8, 2, 64, 64, True, id="gqa-per-kv-idx"),
        pytest.param(16, 1, 576, 512, False, id="absorbed-mla"),
    ],
)
def test_indexed_attention_matches_reference(
    dtype: torch.dtype,
    heads: int,
    kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    per_kv_head: bool,
) -> None:
    batch, seq_q, seq_k, count = 2, 23, 37, 19
    q = torch.randn(batch, seq_q, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq_k, kv_heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(batch, seq_k, kv_heads, v_head_dim, device="cuda", dtype=dtype, requires_grad=True)
    idx = _random_indices(batch, seq_q, seq_k, count, kv_heads if per_kv_head else None, "cuda")
    grad_out = torch.randn(batch, seq_q, heads, v_head_dim, device="cuda", dtype=dtype)

    q_ref = q.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()
    v_ref = v.detach().clone().requires_grad_()

    out = indexed_attention(q, k, v, idx)
    out.backward(grad_out)

    out_ref = indexed_attention_torch(q_ref, k_ref, v_ref, idx)
    out_ref.backward(grad_out)

    rtol, atol = tolerances(dtype)
    assert_close(out, out_ref, rtol=rtol, atol=atol)
    assert torch.equal(out[:, 0], torch.zeros_like(out[:, 0]))
    assert_close(q.grad, q_ref.grad, rtol=rtol, atol=atol)
    assert_close(k.grad, k_ref.grad, rtol=rtol, atol=atol)
    assert_close(v.grad, v_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.local
def test_indexed_attention_shared_value_prefix_and_strided() -> None:
    batch, seq, heads, dim, v_dim = 1, 17, 16, 576, 512
    q_full = torch.randn(batch, seq * 2, heads, dim, device="cuda", dtype=torch.bfloat16)
    q = q_full[:, ::2].detach().requires_grad_()
    k = torch.randn(batch, seq, 1, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = k[..., :v_dim]
    idx = _random_indices(batch, seq, seq, 11, None, "cuda")
    grad_out = torch.randn(batch, seq, heads, v_dim, device="cuda", dtype=torch.bfloat16)

    q_ref = q.detach().clone().requires_grad_()
    k_ref = k.detach().clone().requires_grad_()

    out = indexed_attention(q, k, v, idx)
    out.backward(grad_out)

    out_ref = indexed_attention_torch(q_ref, k_ref, k_ref[..., :v_dim], idx)
    out_ref.backward(grad_out)

    assert not q.is_contiguous()
    assert not v.is_contiguous()
    assert_close(out, out_ref, rtol=3e-2, atol=5e-2)
    assert_close(q.grad, q_ref.grad, rtol=3e-2, atol=5e-2)
    assert_close(k.grad, k_ref.grad, rtol=3e-2, atol=5e-2)


@pytest.mark.local
@pytest.mark.parametrize("shape", [(0, 4, 4, 32, 8), (2, 0, 4, 32, 8), (2, 4, 4, 32, 0)])
def test_indexed_attention_empty_tensors(shape: tuple[int, int, int, int, int]) -> None:
    batch, seq, heads, dim, count = shape
    q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(batch, seq, 2, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(batch, seq, 2, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.zeros(batch, seq, count, device="cuda", dtype=torch.int32)

    out = indexed_attention(q, k, v, idx)
    assert out.shape == (batch, seq, heads, dim)
    out.sum().backward()
    assert torch.equal(q.grad, torch.zeros_like(q))
    assert torch.equal(k.grad, torch.zeros_like(k))
    assert torch.equal(v.grad, torch.zeros_like(v))


@pytest.mark.local
@pytest.mark.parametrize("direction", [GradDirection.inputs, GradDirection.weight])
def test_indexed_attention_split_backward(direction: GradDirection) -> None:
    q = torch.randn(1, 9, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 12, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    idx = _random_indices(1, 9, 12, 6, None, "cuda")
    out = indexed_attention(q, k, v, idx)
    grad_out = torch.randn_like(out)
    with GLOBAL_GRAD_CONTEXT.with_directions(direction):
        out.backward(grad_out)

    if direction == GradDirection.inputs:
        expected = torch.autograd.grad(indexed_attention_torch(q, k, v, idx), (q, k, v), grad_out)
        rtol, atol = tolerances(q.dtype)
        assert_close((q.grad, k.grad, v.grad), expected, rtol=rtol, atol=atol)
    else:
        assert q.grad is None
        assert k.grad is None
        assert v.grad is None


@pytest.mark.local
def test_indexed_attention_bf16_dominant_key() -> None:
    # Logits of 3 and 0 give the first key about 95% of the attention mass.
    q = torch.full((1, 1, 1, 1), 3.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.tensor([1.0, 0.0], device="cuda", dtype=q.dtype).view(1, 2, 1, 1).requires_grad_()
    v = torch.tensor([5.0, 0.0], device="cuda", dtype=q.dtype).view(1, 2, 1, 1)
    idx = torch.tensor([[[0, 1]]], device="cuda", dtype=torch.int32)

    actual = torch.autograd.grad(indexed_attention(q, k, v, idx).sum(), (q, k))
    expected = torch.autograd.grad(indexed_attention_torch(q, k, v, idx).sum(), (q, k))
    # Allow one bf16 rounding step while catching the 5% query gradient error from the rounded output.
    assert_close(actual, expected, rtol=0.01, atol=0.0)


@pytest.mark.local
@pytest.mark.parametrize("input_name", ["q", "k", "v"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_indexed_attention_partial_requires_grad(input_name: str, dtype: torch.dtype) -> None:
    q = torch.randn(1, 9, 8, 32, device="cuda", dtype=dtype, requires_grad=input_name == "q")
    k = torch.randn(1, 12, 2, 32, device="cuda", dtype=dtype, requires_grad=input_name == "k")
    v = torch.randn_like(k, requires_grad=input_name == "v")
    idx = _random_indices(1, 9, 12, 6, None, "cuda")

    indexed_attention(q, k, v, idx).sum().backward()
    reference = indexed_attention_torch(q, k, v, idx)
    rtol, atol = tolerances(dtype)
    for tensor in (q, k, v):
        if tensor.requires_grad:
            (expected,) = torch.autograd.grad(reference.sum(), tensor)
            assert_close(tensor.grad, expected, rtol=rtol, atol=atol)
        else:
            assert tensor.grad is None


@pytest.mark.local
def test_indexed_attention_validation_and_determinism() -> None:
    q = torch.randn(1, 4, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 4, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(1, 4, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.zeros(1, 4, 2, device="cuda", dtype=torch.int32)

    with pytest.raises(ValueError, match="CUDA"):
        indexed_attention(q.cpu(), k.cpu(), v.cpu(), idx.cpu())
    with pytest.raises(ValueError, match="same dtype"):
        indexed_attention(q, k.float(), v, idx)
    with pytest.raises(ValueError, match="int32 or int64"):
        indexed_attention(q, k, v, idx.float())
    with pytest.raises(ValueError, match="indices shape"):
        indexed_attention(q, k, v, torch.zeros(1, 4, 3, 2, device="cuda", dtype=torch.int32))
    with pytest.raises(ValueError, match="Head dimension"):
        indexed_attention(
            torch.randn(1, 4, 4, 800, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 4, 2, 800, device="cuda", dtype=torch.bfloat16),
            v,
            idx,
        )

    out = indexed_attention(q, k, v, idx)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="deterministic"):
            out.sum().backward()
    finally:
        torch.use_deterministic_algorithms(prev)
