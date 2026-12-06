from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import torch
from d9d_kernels.dsa.scores import causal_index_scores, grouped_causal_topk
from d9d_kernels.dsa.topk import topk_selector


@contextmanager
def detached_projections(device: torch.device) -> Generator[None, None, None]:
    """Runs routing or teacher projections outside autograd.

    Yields:
        The scope in which to compute the projections.
    """
    # Autocast may reuse a cast made under no_grad for a later differentiable projection.
    with (
        torch.no_grad(),
        torch.autocast(
            device.type,
            dtype=torch.get_autocast_dtype(device.type),
            enabled=torch.is_autocast_enabled(device.type),
            cache_enabled=False,
        ),
    ):
        yield


def additive_bias(mask: torch.Tensor) -> torch.Tensor:
    """Converts a boolean mask to an additive bias, retaining existing additive biases.

    Returns:
        An additive bias with -inf at excluded positions.
    """
    if not mask.requires_grad:
        # Convert only the stored values of a broadcast mask.
        mask = mask[tuple(slice(1) if stride == 0 else slice(None) for stride in mask.stride())]
    if mask.dtype == torch.bool:
        return torch.zeros_like(mask, dtype=torch.float32).masked_fill_(~mask, -torch.inf)
    return mask.float()


def expand_attention_bias(mask: torch.Tensor | None, batch: int, heads: int, seq: int) -> torch.Tensor | None:
    """Broadcasts padding and per-head attention biases to the attention shape.

    Returns:
        A broadcast view of the bias, or ``None``.
    """
    if mask is None:
        return None
    expanded = mask.broadcast_to((batch, heads, seq, seq))
    shared_heads = mask.ndim < 3 or mask.size(-3) == 1 or (expanded.stride(1) == 0 and not mask.requires_grad)
    return additive_bias(mask).broadcast_to((batch, 1 if shared_heads else heads, seq, seq))


_SCORE_BUDGET = 1 << 22


class _FloatOutputBmm(torch.autograd.Function):
    """CUDA bmm with low-precision operands and an FP32 result."""

    @staticmethod
    def forward(ctx: Any, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return torch.bmm(left, right.to(left.dtype), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (grad,) = grad_outputs
        left, right = ctx.saved_tensors
        with torch.autocast(grad.device.type, enabled=False):
            dleft = torch.bmm(grad, right.transpose(1, 2).float())
            dright = torch.bmm(left.transpose(1, 2).float(), grad)
        return dleft.to(left.dtype), dright.to(right.dtype)


def query_key_dots(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Computes FP32 dot products between rows of equally batched query and key matrices.

    Returns:
        Scores with shape ``(..., query_rows, key_rows)``.
    """
    left = queries.reshape(-1, *queries.shape[-2:])
    right = keys.reshape(-1, *keys.shape[-2:]).transpose(1, 2)
    if queries.is_cuda and torch.version.hip is None and queries.dtype in {torch.float16, torch.bfloat16}:
        dots = _FloatOutputBmm.apply(left, right)
    else:
        dots = torch.bmm(left.float(), right.float())
    return dots.reshape(*queries.shape[:-1], keys.size(-2))


def score_keys(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Computes gated ReLU dot products over the supplied keys.

    Returns:
        Float32 index scores.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        dots = query_key_dots(q.flatten(1, 2), k).unflatten(1, q.shape[1:3])
        return ((dots * q.size(-1) ** -0.5).relu() * weights.unsqueeze(-1)).sum(dim=2)


@torch.no_grad()
def select_keys(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    top_k: int,
    bias: torch.Tensor | None,
    *,
    causal: bool = True,
    segments: torch.Tensor | None = None,
) -> torch.Tensor:
    """Selects shared keys in bounded query chunks.

    Returns:
        Causal indices padded with -1, or sorted indices for unrestricted routing.
        Shape: ``(batch, seq, min(seq, top_k))``.
    """
    batch, seq = q.shape[:2]
    count = min(seq, top_k)
    result = torch.empty((batch, seq, count), device=q.device, dtype=torch.int32 if causal else torch.int64)
    select = topk_selector(q.device, seq, count) if causal else None
    if result.numel() == 0:
        return result
    fused = (
        causal
        and q.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and q.dtype in {torch.bfloat16, torch.float16}
        and q.size(2) <= 128
        and q.size(3) <= 256
    )
    if fused:
        q, k, weights = q.contiguous(), k.contiguous(), weights.contiguous()
    # The fused scorer writes one FP32 score per key. A 64 MiB block amortizes top-k launches on long prefixes.
    budget = 4 * _SCORE_BUDGET if fused else _SCORE_BUDGET
    chunk = max(1, budget // max(1, batch * seq * (1 if fused else q.size(2))))
    grouped = (
        fused
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and q.dtype == k.dtype == weights.dtype == torch.bfloat16
        and q.shape[2:] == (8, 64)
        and count == 2048
        and seq >= 65536
        and bias is None
        and segments is None
    )
    if grouped:
        # One maximum per eight keys. Use dense scores until pruning can halve the candidate width.
        # Both temporary score tensors are capped at 256 MiB for a single query chunk.
        chunk = min(2048, max(1, (1 << 26) // (batch * max(16 * count, (seq + 7) // 8))))
    positions = torch.arange(seq, device=q.device)
    for start in range(0, seq, chunk):
        end = min(start + chunk, seq)
        width = max(count, end) if causal else seq
        if grouped and width >= 16 * count:
            result[:, start:end] = grouped_causal_topk(q, k, weights, start, end - start, width, count)
            continue
        if fused:
            scores = causal_index_scores(q, k, weights, start, end - start, key_count=width)
        else:
            scores = score_keys(q[:, start:end], k[:, :width], weights[:, start:end])
            if causal:
                scores.masked_fill_(positions[:width] > positions[start:end, None], -torch.inf)
        if bias is not None:
            scores += (
                bias[:, :, start:end, :width].amax(dim=1)
                if bias.stride(1) != 0 and bias.size(1) > 1
                else bias[:, 0, start:end, :width]
            )
        if segments is not None:
            scores.masked_fill_(segments[:width] != segments[start:end, None], -torch.inf)
        result[:, start:end] = select(scores, count) if select is not None else scores.topk(count).indices
        del scores
    return result
