from collections.abc import Sequence

import torch

from .types import SdpaOutput


def _finite_or_zero(lse: torch.Tensor) -> torch.Tensor:
    # A log-sum-exp of -inf marks a query that sees nothing. Its weights must be zero, not exp(-inf + inf) = NaN.
    return lse.masked_fill(lse == float("-inf"), 0.0)


def merge_sdpa_outputs(outputs: Sequence[SdpaOutput], sink: torch.Tensor | None = None) -> SdpaOutput:
    """Merges results over disjoint keys of the same queries into one softmax, with the output in ``torch.float32``.

    The merge is associative, so a schedule can merge blocks as they arrive and pass the sink last. The sink is a
    key with the scaled score ``sink`` and a zero value.

    Args:
        outputs: The results to merge.
        sink: The scaled score of the sink, or ``None``. Shape: broadcastable to ``(num_heads, total_q)``, e.g.
            ``(num_heads, 1)`` for a sink per head.

    Returns:
        The merged result.

    Raises:
        ValueError: If ``outputs`` is empty.
    """
    if not outputs:
        raise ValueError("merge_sdpa_outputs() needs at least one output.")

    lses = [output.lse for output in outputs]
    if sink is not None:
        lses.append(sink.float().expand_as(lses[0]))
    lse = torch.logsumexp(torch.stack(lses), dim=0)

    safe_lse = _finite_or_zero(lse)
    out = torch.zeros_like(outputs[0].out, dtype=torch.float32)
    for output in outputs:
        # (num_heads, total_q) -> (total_q, num_heads, 1)
        weight = torch.exp(output.lse - safe_lse).T.unsqueeze(-1)
        out += output.out.float() * weight

    return SdpaOutput(out=out, lse=lse)


def sdpa_sink_gradient(
    merged: SdpaOutput, grad_out: torch.Tensor, grad_lse: torch.Tensor | None, sink: torch.Tensor
) -> torch.Tensor:
    """Computes the gradient of the sink from a merged result that includes it.

    Args:
        merged: The merged result that includes the sink.
        grad_out: The gradient of ``merged.out``.
        grad_lse: The gradient of ``merged.lse``, or ``None`` if nothing reads it.
        sink: The scaled score of the sink. Shape: broadcastable to ``(num_heads, total_q)``.

    Returns:
        The gradient of ``sink``, in its shape and dtype.
    """
    # The sink gets the probability p = exp(sink - lse). It raises lse by p and scales the output by (1 - p).
    sink_probs = torch.exp(sink.float() - _finite_or_zero(merged.lse))
    sink_probs = sink_probs.masked_fill(merged.lse == float("-inf"), 0.0)

    # (total_q, num_heads, v_head_dim) -> (num_heads, total_q)
    grad = -(grad_out.float() * merged.out.float()).sum(dim=-1).T
    if grad_lse is not None:
        grad = grad + grad_lse

    return (sink_probs * grad).sum_to_size(sink.shape).to(sink.dtype)
