import pytest
import torch
from d9d_autograd.split_backward import GLOBAL_GRAD_CONTEXT, GradDirection
from d9d_kernel.sparse_attention import compressed_attention
from torch.testing import assert_close

from d9d_kernel_dev.sparse_attention.reference_impl import compressed_attention_torch


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2
    return 3e-2, 3e-2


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
    torch.manual_seed(42)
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

    rtol, atol = _tolerances(dtype)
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
@pytest.mark.parametrize(
    ("direction", "computes_inputs", "computes_sink"),
    [(GradDirection.inputs, True, False), (GradDirection.weight, False, True)],
)
def test_compressed_attention_split_backward(
    direction: GradDirection,
    computes_inputs: bool,
    computes_sink: bool,
) -> None:
    torch.manual_seed(9)
    q = torch.randn(1, 20, 8, 64, device="cuda", dtype=torch.bfloat16)
    local_kv = torch.randn(1, 20, 64, device="cuda", dtype=torch.bfloat16)
    comp_kv = torch.randn(1, 5, 64, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(8, device="cuda", dtype=torch.float32)
    grad_out = torch.randn_like(q)

    q_full = q.clone().requires_grad_()
    local_full = local_kv.clone().requires_grad_()
    comp_full = comp_kv.clone().requires_grad_()
    sink_full = sink.clone().requires_grad_()
    compressed_attention(q_full, local_full, comp_full, sink_full, window=4, ratio=4).backward(grad_out)

    q_k = q.clone().requires_grad_()
    local_k = local_kv.clone().requires_grad_()
    comp_k = comp_kv.clone().requires_grad_()
    sink_k = sink.clone().requires_grad_()
    out = compressed_attention(q_k, local_k, comp_k, sink_k, window=4, ratio=4)
    with GLOBAL_GRAD_CONTEXT.with_directions(direction):
        out.backward(grad_out)

    assert (q_k.grad is not None) == computes_inputs
    assert (local_k.grad is not None) == computes_inputs
    assert (comp_k.grad is not None) == computes_inputs
    assert (sink_k.grad is not None) == computes_sink
    if computes_inputs:
        assert_close(q_k.grad, q_full.grad)
        assert_close(local_k.grad, local_full.grad)
        assert_close(comp_k.grad, comp_full.grad)
    if computes_sink:
        assert_close(sink_k.grad, sink_full.grad)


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
