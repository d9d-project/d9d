from itertools import pairwise

import torch
from d9d_kernel.dsa.selected_scores import selected_dots, supports_selected_dots
from d9d_kernel.qsa.kl import selected_block_kl
from torch.utils.checkpoint import checkpoint

from ..types import VarlenMetadata


def block_kl(
    q: torch.Tensor,
    k: torch.Tensor,
    tq: torch.Tensor,
    tk: torch.Tensor,
    chosen: torch.Tensor,
    tokens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Distills per-head attention into a distribution over complete blocks.

    Returns:
        Mean KL over queries; a query without complete blocks contributes zero.
    """
    b, seq, heads, d = tq.shape
    size = chosen.size(-1)
    if not size or not b or not seq:
        return q.flatten()[:0].float().sum() + k.flatten()[:0].float().sum()
    if (
        q.dtype == torch.bfloat16
        and q.size(2) <= 64
        and q.size(-1) <= 256
        and size <= 1024
        and supports_selected_dots(q)
        and supports_selected_dots(tq)
    ):
        return selected_block_kl(q, k, tq, tk, chosen, tokens, scale)
    # Limit temporary teacher scores, including gathered keys in the eager implementation.
    per_slot = max(
        heads,
        q.size(2),
        0 if supports_selected_dots(tq) else tk.size(2) * d,
        0 if supports_selected_dots(q) else k.size(-1),
    )
    chunk = max(1, (1 << 23) // (b * (size * 4 + 3) * per_slot))

    def partial(query: torch.Tensor, keys: torch.Tensor, start: int) -> torch.Tensor:
        end = start + query.size(1)
        ids = chosen[:, start:end]
        with torch.no_grad():
            token_ids = tokens[:, start:end]
            teacher = (selected_dots(tq[:, start:end], tk, token_ids) * scale).masked_fill(
                token_ids[:, :, None, :] < 0, -torch.inf
            )
            # Average normalized head probabilities before taking the maximum within a block.
            log_target = teacher.log_softmax(-1).logsumexp(2)[..., : size * 4].unflatten(-1, (size, 4)).amax(-1)
            empty = (ids < 0).all(-1, keepdim=True)
            target = log_target.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
        logits = selected_dots(query, keys.unsqueeze(2), ids).relu().sum(2)
        log_p = logits.masked_fill(ids < 0, -torch.inf).masked_fill(empty, 0.0).log_softmax(-1)
        return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)).sum()

    total = q.new_zeros((), dtype=torch.float32)
    # Share one fp32 accumulator for key gradients across chunks.
    keys = k.float()
    for start in range(0, seq, chunk):
        args = (q[:, start : start + chunk], keys, start)
        total = total + (
            checkpoint(partial, *args, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled() and chunk < seq
            else partial(*args)
        )
    return total / (b * seq)


def dense_block_kl(
    q: torch.Tensor, k: torch.Tensor, tq: torch.Tensor, tk: torch.Tensor, scale: float, varlen: VarlenMetadata | None
) -> torch.Tensor:
    """Returns the full-history indexer KL, using matrix products over each packed document."""
    batch, n, heads, _ = tq.shape
    total = q.flatten()[:0].float().sum() + k.flatten()[:0].float().sum()
    cuts = [0, n] if varlen is None else varlen.cu_seqlens.tolist()
    groups = heads // tk.size(2)
    positions = torch.arange(n, device=q.device)

    @torch.autocast(q.device.type, enabled=False)
    def partial(iq: torch.Tensor, ik: torch.Tensor, start: int, end: int, first: int, offset: int) -> torch.Tensor:
        length = end - first
        count = length // 4
        if not count:
            return iq.flatten()[:0].sum()
        # The attention teacher mixes head probabilities before max-pooling four-token blocks.
        with torch.no_grad():
            future = positions[:length] > positions[start - first : length, None]
            mixed = iq.new_full((batch, end - start, length), -torch.inf, dtype=torch.float32)
            for kv in range(tk.size(2)):
                query = tq[:, start:end, kv * groups : (kv + 1) * groups].flatten(1, 2).float()
                logits = (query @ tk[:, first:end, kv].float().transpose(1, 2)).unflatten(
                    1, (end - start, groups)
                ) * scale
                mixed = torch.logaddexp(
                    mixed, logits.masked_fill(future[:, None], -torch.inf).log_softmax(-1).logsumexp(2)
                )
            scores = mixed[..., : count * 4].unflatten(-1, (count, 4)).amax(-1)
            invalid = positions[:count] >= (positions[start - first : length, None] + 1) // 4
            empty = invalid.all(-1, keepdim=True)
            target = scores.masked_fill(invalid, -torch.inf).masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
        scores = (
            (iq.float().flatten(1, 2) @ ik[:, offset : offset + count].transpose(1, 2))
            .unflatten(1, (end - start, iq.size(2)))
            .relu()
            .sum(2)
        )
        logp = scores.masked_fill(invalid, -torch.inf).masked_fill(empty, 0.0).log_softmax(-1)
        return (torch.special.xlogy(target, target) - target * logp.masked_fill(target == 0, 0.0)).sum()

    offset = 0
    keys = k.float()
    for first, last in pairwise(cuts):
        length = last - first
        if length >= 4:
            chunk = max(1, (1 << 25) // max(1, batch * length * max(groups, q.size(2) // 4)))
            for start in range(first, last, chunk):
                end = min(last, start + chunk)
                args = (q[:, start:end], keys, start, end, first, offset)
                total = total + (
                    checkpoint(partial, *args, use_reentrant=False, preserve_rng_state=False)
                    if torch.is_grad_enabled() and chunk < length
                    else partial(*args)
                )
        offset += length // 4
    return total / max(1, batch * n)
