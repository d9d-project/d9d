import pytest
import torch
from d9d_autograd.split_backward import GLOBAL_GRAD_CONTEXT, GradDirection
from d9d_kernel.sparse_attention import compressed_attention
from torch.testing import assert_close

from d9d_kernel_dev.sparse_attention.reference_impl import compressed_attention_torch
from d9d_kernel_dev.sparse_attention.tolerances import tolerances


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(("window", "ratio", "head_dim"), [(8, 4, 64), (0, 4, 64), (4, 8, 256)])
def test_compressed_attention_matches_reference(
    dtype: torch.dtype,
    sparse: bool,
    window: int,
    ratio: int,
    head_dim: int,
) -> None:
    batch, seq_len, heads = 2, 37, 8
    comp_len = seq_len // ratio
    q = torch.randn(batch, seq_len, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    local_kv = torch.randn(batch, seq_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    comp_kv = torch.randn(batch, comp_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
    sink = torch.randn(heads, device="cuda", dtype=torch.float32, requires_grad=True)
    indices = None
    if sparse:
        indices = torch.randint(-1, max(1, comp_len), (batch, seq_len, 4), device="cuda", dtype=torch.int32)
    grad_out = torch.randn_like(q)

    q_ref = q.detach().clone().requires_grad_()
    local_ref = local_kv.detach().clone().requires_grad_()
    comp_ref = comp_kv.detach().clone().requires_grad_()
    sink_ref = sink.detach().clone().requires_grad_()

    out = compressed_attention(q, local_kv, comp_kv, sink, window=window, ratio=ratio, indices=indices)
    out.backward(grad_out)

    out_ref = compressed_attention_torch(
        q_ref, local_ref, comp_ref, sink_ref, window=window, ratio=ratio, indices=indices
    )
    out_ref.backward(grad_out)

    rtol, atol = tolerances(dtype)
    assert_close(out, out_ref, rtol=rtol, atol=atol)
    assert_close(q.grad, q_ref.grad, rtol=rtol, atol=atol)
    if window > 0:
        assert_close(local_kv.grad, local_ref.grad, rtol=rtol, atol=atol)
    else:
        assert local_kv.grad is not None
        assert torch.equal(local_kv.grad, torch.zeros_like(local_kv))
    assert_close(comp_kv.grad, comp_ref.grad, rtol=rtol, atol=atol)
    assert_close(sink.grad, sink_ref.grad, rtol=rtol, atol=atol)


@pytest.mark.local
@pytest.mark.parametrize("direction", [GradDirection.inputs, GradDirection.weight])
def test_compressed_attention_split_backward(direction: GradDirection) -> None:
    q = torch.randn(1, 20, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    local_kv = torch.randn(1, 20, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    comp_kv = torch.randn(1, 5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sink = torch.randn(8, device="cuda", dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn_like(q)

    out = compressed_attention(q, local_kv, comp_kv, sink, window=4, ratio=4)
    with GLOBAL_GRAD_CONTEXT.with_directions(direction):
        out.backward(grad_out)

    reference = compressed_attention_torch(q, local_kv, comp_kv, sink, window=4, ratio=4)
    rtol, atol = tolerances(q.dtype)
    if direction == GradDirection.inputs:
        expected = torch.autograd.grad(reference, (q, local_kv, comp_kv), grad_out)
        assert_close((q.grad, local_kv.grad, comp_kv.grad), expected, rtol=rtol, atol=atol)
        assert sink.grad is None
    else:
        (expected_sink,) = torch.autograd.grad(reference, sink, grad_out)
        assert_close(sink.grad, expected_sink, rtol=rtol, atol=atol)
        assert q.grad is None
        assert local_kv.grad is None
        assert comp_kv.grad is None


@pytest.mark.local
def test_compressed_attention_validation_and_determinism() -> None:
    q = torch.randn(1, 8, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    local_kv = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    comp_kv = torch.randn(1, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sink = torch.zeros(4, device="cuda", dtype=torch.float32, requires_grad=True)

    with pytest.raises(ValueError, match="CUDA"):
        compressed_attention(q.cpu(), local_kv.cpu(), comp_kv.cpu(), sink.cpu(), window=4, ratio=4)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        compressed_attention(q, local_kv, comp_kv, torch.zeros(5, device="cuda"), window=4, ratio=4)
    with pytest.raises(ValueError, match="non-negative"):
        compressed_attention(q, local_kv, comp_kv, sink, window=-1, ratio=4)
    with pytest.raises(ValueError, match="indices shape"):
        compressed_attention(
            q,
            local_kv,
            comp_kv,
            sink,
            window=4,
            ratio=4,
            indices=torch.zeros(1, 7, 2, device="cuda", dtype=torch.int32),
        )

    out = compressed_attention(q, local_kv, comp_kv, sink, window=4, ratio=4)
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with pytest.raises(RuntimeError, match="deterministic"):
            out.sum().backward()
    finally:
        torch.use_deterministic_algorithms(prev)
