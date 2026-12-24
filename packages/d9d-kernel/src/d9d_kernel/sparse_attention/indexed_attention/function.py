from typing import Any

import torch
from d9d_autograd.split_backward import GradDirection, needs_input_grad
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from .._common import split_head_dim, validate_cuda_dtype
from .op import indexed_attention_backward, indexed_attention_forward

_INDEX_DTYPES = (torch.int32, torch.int64)


class IndexedAttentionFunction(Function):
    """Autograd function for token-indexed sparse attention."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        scale: float,
        save_residual: bool,
    ) -> torch.Tensor:
        out, lse, residual = indexed_attention_forward(q, k, v, indices, scale, save_residual=save_residual)
        ctx.save_for_backward(q, k, v, indices, out, lse, residual)
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None, None]:
        q, k, v, indices, out, lse, residual = ctx.saved_tensors
        grad_q, grad_k, grad_v = indexed_attention_backward(
            grad_output,
            q,
            k,
            v,
            indices,
            out,
            lse,
            ctx.scale,
            residual=residual,
            compute_grad_q=needs_input_grad(ctx, 0, GradDirection.inputs),
            compute_grad_k=needs_input_grad(ctx, 1, GradDirection.inputs),
            compute_grad_v=needs_input_grad(ctx, 2, GradDirection.inputs),
        )
        return grad_q, grad_k, grad_v, None, None, None


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    validate_cuda_dtype(q, "q")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q ({q.ndim}D), k ({k.ndim}D) and v ({v.ndim}D) must be 4D tensors "
            "of shape (batch, seq_len, heads, head_dim)."
        )
    if {k.device, v.device, indices.device} != {q.device}:
        raise ValueError(
            f"All inputs must live on the same device, got q ({q.device}), k ({k.device}), "
            f"v ({v.device}) and indices ({indices.device})."
        )
    if {k.dtype, v.dtype} != {q.dtype}:
        raise ValueError(f"q ({q.dtype}), k ({k.dtype}) and v ({v.dtype}) must have the same dtype.")
    if indices.dtype not in _INDEX_DTYPES:
        raise ValueError(f"indices dtype ({indices.dtype}) must be int32 or int64.")

    batch, seq_q, heads, head_dim = q.shape
    k_batch, seq_k, kv_heads, k_dim = k.shape
    v_batch, v_seq_k, v_kv_heads, v_head_dim = v.shape
    if (k_batch, k_dim) != (batch, head_dim) or (v_batch, v_seq_k, v_kv_heads) != (batch, seq_k, kv_heads):
        raise ValueError(
            f"Incompatible tensor shapes: q ({tuple(q.shape)}), k ({tuple(k.shape)}), v ({tuple(v.shape)})."
        )
    if kv_heads < 1 or heads < 1 or heads % kv_heads != 0:
        raise ValueError(f"Query head count ({heads}) must be a positive multiple of KV head count ({kv_heads}).")
    split_head_dim(head_dim, max_dim=768)
    if not 1 <= v_head_dim <= 512:
        raise ValueError(f"Value head dimension ({v_head_dim}) must be in [1, 512].")

    valid_3d = indices.ndim == 3 and indices.shape[:2] == (batch, seq_q)
    valid_4d = indices.ndim == 4 and indices.shape[:3] == (batch, seq_q, kv_heads)
    if not (valid_3d or valid_4d):
        raise ValueError(
            f"indices shape ({tuple(indices.shape)}) must be ({batch}, {seq_q}, count) "
            f"or ({batch}, {seq_q}, {kv_heads}, count)."
        )


def indexed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Computes scaled dot-product attention over per-query selected key indices.

    Each query attends only to the keys listed in ``indices``. Indices outside ``[0, seq_k)``
    (such as ``-1`` padding) are masked out; a query with no valid keys produces zeros.

    Args:
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        v: Values. Shape: ``(batch, seq_k, kv_heads, v_head_dim)``.
        indices: Selected key positions per query (``int32`` or ``int64``). Pass a 3D tensor
            to share one selection across all KV heads, or a 4D tensor for per-KV-head selection.
            Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.
        scale: Logit scale factor. Defaults to ``head_dim ** -0.5``.

    Returns:
        Attention output tensor with the dtype of ``q``. Shape: ``(batch, seq_q, heads, v_head_dim)``.

    Raises:
        ValueError: If tensor devices, dtypes, dimensions or shapes are incompatible.
    """
    _validate_inputs(q, k, v, indices)
    actual_scale = q.shape[-1] ** -0.5 if scale is None else scale
    save_residual = q.dtype == torch.bfloat16 and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)
    return IndexedAttentionFunction.apply(q, k, v, indices, actual_scale, save_residual)
