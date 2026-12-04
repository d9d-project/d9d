from collections.abc import Sequence

import torch

from d9d.kernel.attention_merge import attention_sink_gradient, merge_attention

from .types import SdpaOutput


def merge_sdpa_outputs(
    outputs: Sequence[SdpaOutput], sink: torch.Tensor | None = None, dtype: torch.dtype = torch.float32
) -> SdpaOutput:
    """Merges results over disjoint keys of the same queries into one softmax.

    The merge is associative, so a schedule can merge blocks as they arrive and pass the sink last. The sink is a
    key with the scaled score ``sink`` and a zero value. The merge runs in a fused Triton kernel, so it needs a CUDA
    GPU.

    Args:
        outputs: The results to merge.
        sink: The scaled score of the sink, or ``None``. Shape: broadcastable to ``(num_heads, total_q)``, e.g.
            ``(num_heads, 1)`` for a sink per head.
        dtype: The dtype of the merged output. Keep ``torch.float32`` for a result that is merged again.

    Returns:
        The merged result.

    Raises:
        ValueError: If ``outputs`` is empty.
    """
    if not outputs:
        raise ValueError("merge_sdpa_outputs() needs at least one output.")

    first, *rest = outputs
    if not rest:
        out, lse = merge_attention(first.out, first.lse, None, None, sink, dtype)
        return SdpaOutput(out=out, lse=lse)

    out, lse = first.out, first.lse
    for i, output in enumerate(rest):
        last = i == len(rest) - 1
        # Intermediate results stay in float32. The sink joins the last merge.
        out, lse = merge_attention(
            out, lse, output.out, output.lse, sink if last else None, dtype if last else torch.float32
        )
    return SdpaOutput(out=out, lse=lse)


def sdpa_sink_gradient(
    merged: SdpaOutput, grad_out: torch.Tensor, grad_lse: torch.Tensor | None, sink: torch.Tensor
) -> torch.Tensor:
    """Computes the gradient of the sink from a merged result that includes it.

    The gradient is computed in a fused Triton kernel, so it needs a CUDA GPU.

    Args:
        merged: The merged result that includes the sink.
        grad_out: The gradient of ``merged.out``.
        grad_lse: The gradient of ``merged.lse``, or ``None`` if nothing reads it.
        sink: The scaled score of the sink. Shape: broadcastable to ``(num_heads, total_q)``.

    Returns:
        The gradient of ``sink``, in its shape and dtype.
    """
    return attention_sink_gradient(merged.out, merged.lse, grad_out, grad_lse, sink)
