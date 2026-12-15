from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from .._common import split_head_dim, validate_cuda_dtype
from .op import selected_dots_backward, selected_dots_forward

_INDEX_DTYPES = (torch.int32, torch.int64)


class SelectedDotsFunction(Function):
    """Autograd function for per-head dot products over selected key indices."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, indices)
        return selected_dots_forward(q, k, indices)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_scores: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        q, k, indices = ctx.saved_tensors
        grad_q, grad_k = selected_dots_backward(
            grad_scores,
            q,
            k,
            indices,
            compute_grad_q=ctx.needs_input_grad[0],
            compute_grad_k=ctx.needs_input_grad[1],
        )
        return grad_q, grad_k, None


def _validate_inputs(q: torch.Tensor, k: torch.Tensor, indices: torch.Tensor) -> None:
    validate_cuda_dtype(q, "q")
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(
            f"q ({q.ndim}D) and k ({k.ndim}D) must be 4D tensors of shape (batch, seq_len, heads, head_dim)."
        )
    if {k.device, indices.device} != {q.device}:
        raise ValueError(
            f"All inputs must live on the same device, got q ({q.device}), k ({k.device}) "
            f"and indices ({indices.device})."
        )
    if k.dtype != q.dtype:
        raise ValueError(f"q ({q.dtype}) and k ({k.dtype}) must have the same dtype.")
    if indices.dtype not in _INDEX_DTYPES:
        raise ValueError(f"indices dtype ({indices.dtype}) must be int32 or int64.")

    batch, seq_q, heads, head_dim = q.shape
    k_batch, _, kv_heads, k_dim = k.shape
    if (k_batch, k_dim) != (batch, head_dim):
        raise ValueError(f"Incompatible shapes: q ({tuple(q.shape)}) and k ({tuple(k.shape)}).")
    if kv_heads < 1 or heads < 1 or heads % kv_heads != 0:
        raise ValueError(f"Query head count ({heads}) must be a positive multiple of KV head count ({kv_heads}).")
    split_head_dim(head_dim, max_dim=768)

    valid_3d = indices.ndim == 3 and indices.shape[:2] == (batch, seq_q)
    valid_4d = indices.ndim == 4 and indices.shape[:3] == (batch, seq_q, kv_heads)
    if not (valid_3d or valid_4d):
        raise ValueError(
            f"indices shape ({tuple(indices.shape)}) must be ({batch}, {seq_q}, count) "
            f"or ({batch}, {seq_q}, {kv_heads}, count)."
        )


def selected_dots(q: torch.Tensor, k: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Computes per-head query-key dot products at selected key indices in fp32.

    Indices outside ``[0, seq_k)`` produce zeros and receive zero gradient.

    Args:
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        indices: Selected key positions per query (``int32`` or ``int64``). Pass a 3D tensor
            to share one selection across all KV heads, or a 4D tensor for per-KV-head selection.
            Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.

    Returns:
        fp32 dot products. Shape: ``(batch, seq_q, heads, count)``.

    Raises:
        ValueError: If tensor devices, dtypes, dimensions or shapes are incompatible.
    """
    _validate_inputs(q, k, indices)
    return SelectedDotsFunction.apply(q, k, indices)
