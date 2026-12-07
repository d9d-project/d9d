import pytest
import torch
from d9d_kernel.attention_merge import attention_sink_gradient, merge_attention
from torch.testing import assert_close

from d9d_kernel_dev.attention_merge.reference_impl import attention_sink_gradient_torch, merge_attention_torch

_TOTAL_Q, _NUM_HEADS = 77, 6


def _lse(empty_rows: bool, every: int = 5, transposed: bool = False) -> torch.Tensor:
    lse = torch.randn(_NUM_HEADS, _TOTAL_Q, device="cuda") * 3
    if empty_rows:
        # Queries that see no key of this result.
        lse[:, ::every] = float("-inf")
    # The same values in a (total_q, num_heads) buffer.
    return lse.T.contiguous().T if transposed else lse


def _sink(kind: str | None) -> torch.Tensor | None:
    match kind:
        case None:
            return None
        case "per_head":
            return torch.randn(_NUM_HEADS, 1, device="cuda")
        case "per_query":
            return torch.randn(_NUM_HEADS, _TOTAL_Q, device="cuda")
        case "per_query_transposed":
            # A projection of the hidden states gives a (total_q, num_heads) sink in the dtype of the model.
            return torch.randn(_TOTAL_Q, _NUM_HEADS, device="cuda", dtype=torch.bfloat16).T
        case _:
            raise ValueError(kind)


@pytest.mark.local
@pytest.mark.parametrize("head_dim", [40, 128, 192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("two_results", "sink"),
    [(True, None), (True, "per_head"), (True, "per_query"), (True, "per_query_transposed"), (False, "per_query")],
)
@pytest.mark.parametrize("empty_rows", [False, True])
@pytest.mark.parametrize("transposed_lse", [False, True])
def test_merge_attention(head_dim, dtype, two_results, sink, empty_rows, transposed_lse) -> None:
    out_a = torch.randn(_TOTAL_Q, _NUM_HEADS, head_dim, device="cuda", dtype=dtype)
    lse_a = _lse(empty_rows, transposed=transposed_lse)
    out_b = torch.randn_like(out_a) if two_results else None
    # Some rows are empty in one result only, and every 15th row in both.
    lse_b = _lse(empty_rows, every=3) if two_results else None
    sink_score = _sink(sink)

    out, lse = merge_attention(out_a, lse_a, out_b, lse_b, sink_score, dtype)
    out_ref, lse_ref = merge_attention_torch(out_a, lse_a, out_b, lse_b, sink_score, dtype)

    assert out.dtype == dtype
    assert_close(lse, lse_ref)
    assert_close(out, out_ref)


@pytest.mark.local
@pytest.mark.parametrize("head_dim", [40, 128])
@pytest.mark.parametrize("sink", ["per_head", "per_query", "per_query_transposed"])
@pytest.mark.parametrize("read_lse", [False, True])
@pytest.mark.parametrize("empty_rows", [False, True])
def test_attention_sink_gradient(head_dim, sink, read_lse, empty_rows) -> None:
    out = torch.randn(_TOTAL_Q, _NUM_HEADS, head_dim, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn_like(out)
    lse = _lse(empty_rows)
    grad_lse = torch.randn_like(lse) if read_lse else None
    sink_score = _sink(sink)

    # The kernel sums each row in another order than PyTorch, so the tolerances are those of a bf16 sum.
    atol, rtol = (1e-3, 1e-2) if sink_score.dtype == torch.bfloat16 else (1e-5, 1e-5)
    assert_close(
        attention_sink_gradient(out, lse, grad_out, grad_lse, sink_score),
        attention_sink_gradient_torch(out, lse, grad_out, grad_lse, sink_score),
        atol=atol,
        rtol=rtol,
    )
