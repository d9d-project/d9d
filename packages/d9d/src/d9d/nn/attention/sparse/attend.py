from collections.abc import Callable, Generator
from contextlib import contextmanager

import torch
from d9d_kernel.sparse_attention import indexed_attention
from torch.utils.checkpoint import checkpoint

from ..sdpa import AttentionWindow, self_attention
from ..sdpa.backend import SdpaBackend
from ..types import VarlenMetadata

_KL_ELEMENT_BUDGET = 1 << 23


@contextmanager
def detached_projections(device: torch.device) -> Generator[None, None, None]:
    """Runs routing or teacher projections outside autograd without poisoning autocast caches.

    Args:
        device: Device of the projected tensors.

    Yields:
        Scope with autograd disabled and autocast weight caching disabled.
    """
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


def sparse_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor | None,
    varlen: VarlenMetadata | None,
    scale: float,
    backend: SdpaBackend[None, None],
) -> torch.Tensor:
    """Computes dense causal attention when ``indices`` is ``None`` or sparse indexed attention otherwise.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        v: Values. Shape: ``(batch, seq_len, kv_heads, v_head_dim)``.
        indices: Selected key positions, or ``None`` for dense causal attention via ``backend``.
        varlen: Segment boundaries for dense packed attention.
        scale: Attention logit scale.
        backend: Configured SDPA backend for dense paths.

    Returns:
        Attention output. Shape: ``(batch, seq_len, heads, v_head_dim)``.
    """
    if indices is None:
        return self_attention(q, k, v, varlen, AttentionWindow(None, 0), scale, backend)
    return indexed_attention(q, k, v, indices, scale)


def kl_divergence_sum(student_scores: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Computes the sum of KL(p_teacher || p_student) over batch and query rows.

    The teacher distribution averages the per-head softmax probabilities of all heads that have
    at least one finite logit. Rows where all student scores are ``-inf`` contribute zero.

    Args:
        student_scores: Student index scores in fp32. Shape: ``(batch, rows, count)``.
        teacher_logits: Detached main-attention logits in fp32. Shape: ``(batch, heads, rows, count)``.

    Returns:
        Scalar fp32 sum of KL divergences over ``(batch, rows)``.
    """
    with torch.no_grad():
        empty_heads = teacher_logits.isneginf().all(dim=-1, keepdim=True)
        probs = teacher_logits.masked_fill(empty_heads, 0.0).softmax(dim=-1).masked_fill(empty_heads, 0.0)
        active_heads = (~empty_heads).sum(dim=1).clamp_min(1)
        target = probs.sum(dim=1) / active_heads
    return kl_divergence_from_target(student_scores, target)


def kl_divergence_from_target(student_scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sums the KL divergence from a teacher distribution to the student across query rows.

    Args:
        student_scores: Student logits with masked entries set to ``-inf``. Shape: ``(batch, rows, count)``.
        target: Detached teacher probabilities, all zero for empty rows. Shape: ``(batch, rows, count)``.

    Returns:
        Scalar fp32 sum of KL divergences.
    """
    empty_student = student_scores.isneginf().all(dim=-1, keepdim=True)
    log_probs = student_scores.masked_fill(empty_student, 0.0).log_softmax(dim=-1)
    log_probs = log_probs.masked_fill(target.eq(0), 0.0)
    return (torch.special.xlogy(target, target) - target * log_probs).sum()


def run_chunked_loss(
    seq_len: int,
    chunk_size: int,
    chunk_fn: Callable[..., torch.Tensor],
    checkpoint_tensors: tuple[torch.Tensor, ...],
    device: torch.device,
) -> torch.Tensor:
    """Evaluates a chunked scalar loss, checkpointing individual chunks only when gradients require it.

    Args:
        seq_len: Total number of query rows.
        chunk_size: Maximum query rows per chunk.
        chunk_fn: Callable taking ``(start, end, *checkpoint_tensors)`` and returning the scalar fp32
            loss sum for that chunk.
        checkpoint_tensors: Differentiable tensors passed through ``torch.utils.checkpoint.checkpoint``.
        device: Device for the accumulator scalar.

    Returns:
        Scalar fp32 sum across all chunks.
    """
    total = torch.zeros((), device=device, dtype=torch.float32)
    if seq_len == 0:
        return total
    recompute = torch.is_grad_enabled() and chunk_size < seq_len and any(t.requires_grad for t in checkpoint_tensors)
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        if recompute:
            part = checkpoint(
                chunk_fn,
                start,
                end,
                *checkpoint_tensors,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            part = chunk_fn(start, end, *checkpoint_tensors)
        total = total + part
    return total


def chunk_size_for(batch: int, per_query_elements: int) -> int:
    """Computes a bounded query chunk size from an element budget.

    Args:
        batch: Batch size.
        per_query_elements: Approximate number of fp32 elements materialized per query row.

    Returns:
        Positive chunk size.
    """
    return max(1, _KL_ELEMENT_BUDGET // max(1, batch * per_query_elements))
