from typing import Any

import torch
from d9d_autograd.split_backward import GradDirection, needs_input_grad
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from .._common import validate_cuda_dtype
from .op import compressed_attention_backward, compressed_attention_forward

_INDEX_DTYPES = (torch.int32, torch.int64)


class CompressedAttentionFunction(Function):
    """Autograd function for shared-KV compressed attention."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        local_kv: torch.Tensor,
        compressed_kv: torch.Tensor,
        sink: torch.Tensor,
        indices: torch.Tensor | None,
        window: int,
        ratio: int,
        scale: float,
    ) -> torch.Tensor:
        out, lse = compressed_attention_forward(
            q,
            local_kv,
            compressed_kv,
            sink,
            window=window,
            ratio=ratio,
            indices=indices,
            scale=scale,
        )
        ctx.save_for_backward(q, local_kv, compressed_kv, sink, indices, out, lse)
        ctx.window = window
        ctx.ratio = ratio
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
    ]:
        q, local_kv, compressed_kv, sink, indices, out, lse = ctx.saved_tensors
        grad_q, grad_local, grad_compressed, grad_sink = compressed_attention_backward(
            grad_output,
            q,
            local_kv,
            compressed_kv,
            sink,
            out,
            lse,
            window=ctx.window,
            ratio=ctx.ratio,
            indices=indices,
            scale=ctx.scale,
            compute_grad_q=needs_input_grad(ctx, 0, GradDirection.inputs),
            compute_grad_local=needs_input_grad(ctx, 1, GradDirection.inputs),
            compute_grad_compressed=needs_input_grad(ctx, 2, GradDirection.inputs),
            compute_grad_sink=needs_input_grad(ctx, 3, GradDirection.weight),
        )
        return grad_q, grad_local, grad_compressed, grad_sink, None, None, None, None


def _validate_indices(indices: torch.Tensor | None, batch: int, seq_len: int, device: torch.device) -> None:
    if indices is None:
        return
    if indices.device != device or indices.dtype not in _INDEX_DTYPES:
        raise ValueError(f"indices ({indices.device}, {indices.dtype}) must be int32 or int64 on {device}.")
    if indices.ndim != 3 or indices.shape[:2] != (batch, seq_len):
        raise ValueError(f"indices shape ({tuple(indices.shape)}) must be ({batch}, {seq_len}, count).")


def _validate_inputs(
    q: torch.Tensor,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    *,
    window: int,
    ratio: int,
    indices: torch.Tensor | None,
) -> None:
    validate_cuda_dtype(q, "q")
    validate_cuda_dtype(sink, "sink")
    if q.ndim != 4 or local_kv.ndim != 3 or compressed_kv.ndim != 3 or sink.ndim != 1:
        raise ValueError(
            f"Expected q 4D, local_kv 3D, compressed_kv 3D and sink 1D; got q ({q.ndim}D), "
            f"local_kv ({local_kv.ndim}D), compressed_kv ({compressed_kv.ndim}D) and sink ({sink.ndim}D)."
        )
    batch, seq_len, heads, head_dim = q.shape
    bad_local = local_kv.shape != (batch, seq_len, head_dim)
    bad_comp = compressed_kv.shape[0] != batch or compressed_kv.shape[2] != head_dim
    if bad_local or bad_comp or sink.shape != (heads,):
        raise ValueError(
            f"Incompatible shapes: q ({tuple(q.shape)}), local_kv ({tuple(local_kv.shape)}), "
            f"compressed_kv ({tuple(compressed_kv.shape)}) and sink ({tuple(sink.shape)})."
        )
    if {local_kv.device, compressed_kv.device, sink.device} != {q.device}:
        raise ValueError("q, local_kv, compressed_kv and sink must live on the same device.")
    if {local_kv.dtype, compressed_kv.dtype} != {q.dtype}:
        raise ValueError(
            f"q ({q.dtype}), local_kv ({local_kv.dtype}) and compressed_kv ({compressed_kv.dtype}) "
            "must have the same dtype."
        )
    if not 1 <= head_dim <= 512 or heads < 1:
        raise ValueError(f"heads ({heads}) must be positive and head_dim ({head_dim}) must be in [1, 512].")
    if window < 0 or ratio < 1:
        raise ValueError(f"window ({window}) must be non-negative and ratio ({ratio}) must be positive.")
    _validate_indices(indices, batch, seq_len, q.device)


def compressed_attention(
    q: torch.Tensor,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    *,
    window: int,
    ratio: int,
    indices: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Computes shared-KV attention over a local sliding window, compressed summaries and a sink.

    Each query at position ``t`` attends to the last ``window`` tokens in ``local_kv``, to the
    completed compressed summaries in ``compressed_kv`` with index below ``(t + 1) // ratio``
    (optionally restricted to ``indices``), and to a learned per-head zero-value sink logit.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        local_kv: Shared per-token keys and values. Shape: ``(batch, seq_len, head_dim)``.
        compressed_kv: Shared compressed summary keys and values. Shape: ``(batch, comp_len, head_dim)``.
        sink: Per-head attention sink logit. Shape: ``(heads,)``.
        window: Number of recent local tokens each query attends to.
        ratio: Number of tokens pooled into each compressed summary.
        indices: Optional selected summary indices per query (``int32`` or ``int64``). If ``None``,
            every query attends to all visible summaries. Shape: ``(batch, seq_len, count)``.
        scale: Logit scale factor. Defaults to ``head_dim ** -0.5``.

    Returns:
        Attention output with the dtype of ``q``. Shape: ``(batch, seq_len, heads, head_dim)``.

    Raises:
        ValueError: If tensor devices, dtypes, dimensions or shapes are incompatible.
    """
    _validate_inputs(q, local_kv, compressed_kv, sink, window=window, ratio=ratio, indices=indices)
    actual_scale = q.shape[-1] ** -0.5 if scale is None else scale
    return CompressedAttentionFunction.apply(q, local_kv, compressed_kv, sink, indices, window, ratio, actual_scale)
