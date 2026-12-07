"""Eager fp32 references of the compressed attention kernels."""

import torch

from d9d_kernel_dev.dsa.reference_impl import index_scores_torch


def _visible_blocks(ids: torch.Tensor | None, blocks: int, rows: torch.Tensor, ratio: int, batch: int) -> torch.Tensor:
    """Returns which compressed rows each query reads: selected, and completed before the query."""
    complete = torch.arange(blocks, device=rows.device) < (rows[:, None] + 1) // ratio
    if ids is None:
        return complete.expand(batch, -1, -1)
    picked = torch.zeros((batch, len(rows), blocks + 1), device=rows.device, dtype=torch.bool)
    picked.scatter_(-1, ids[:, rows].long().masked_fill((ids[:, rows] < 0) | (ids[:, rows] >= blocks), blocks), True)
    return picked[..., :blocks] & complete


def compressed_attention_torch(
    q: torch.Tensor,
    local: torch.Tensor,
    compressed: torch.Tensor,
    ids: torch.Tensor | None,
    sink: torch.Tensor,
    window: int,
    ratio: int,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shared-KV attention over the last ``window`` tokens and the visible compressed rows, with a softmax sink.

    The keys are also the values. A compressed row ``j`` is visible to the query at position ``p`` if it is selected
    (all rows when ``ids`` is ``None``) and its window is complete: ``j < (p + 1) // ratio``.

    Returns:
        Outputs of the requested rows (all by default), (batch, rows, heads, dim), in fp32.
    """
    batch, seq, _, dim = q.shape
    rows = torch.arange(seq, device=q.device) if rows is None else rows
    tokens = torch.arange(seq, device=q.device)
    recent = (tokens <= rows[:, None]) & (tokens > rows[:, None] - window)
    mask = torch.cat((recent.expand(batch, -1, -1), _visible_blocks(ids, compressed.size(1), rows, ratio, batch)), -1)
    kv = torch.cat((local, compressed), 1).float()
    logits = torch.einsum("brhd,bkd->brhk", q[:, rows].float(), kv) * dim**-0.5
    logits = logits.masked_fill(~mask[:, :, None], -torch.inf)
    sinks = sink.float()[None, None, :, None].expand(*logits.shape[:-1], 1)
    probs = torch.cat((logits, sinks), -1).softmax(-1)[..., :-1]
    return torch.einsum("brhk,bkd->brhd", probs, kv)


def compressed_indexer_kl_torch(
    qi: torch.Tensor,
    ki: torch.Tensor,
    gates: torch.Tensor,
    ids: torch.Tensor,
    main_q: torch.Tensor,
    local: torch.Tensor,
    compressed: torch.Tensor,
    sink: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """Summed KL from the attention teacher on the selected compressed rows to the compressed indexer.

    The teacher of a query sums over heads the attention probability of each selected compressed row, where the
    attention covers the last ``window`` tokens, the selected rows and the sink, and normalizes the sums. The student
    is the softmax of the gated sum of rectified index dot products. A query without selected rows contributes zero.
    """
    batch, seq, heads, dim = main_q.shape
    valid = (ids >= 0) & (ids < compressed.size(1))
    with torch.no_grad():
        rows = torch.arange(seq, device=qi.device)
        recent = (rows <= rows[:, None]) & (rows > rows[:, None] - window)
        local_logits = torch.einsum("brhd,bkd->brhk", main_q.float(), local.float()) * dim**-0.5
        local_logits = local_logits.masked_fill(~recent[None, :, None], -torch.inf)
        picked = compressed.float()[torch.arange(batch, device=qi.device)[:, None, None], ids.clamp_min(0).long()]
        picked_logits = torch.einsum("brhd,brkd->brhk", main_q.float(), picked) * dim**-0.5
        picked_logits = picked_logits.masked_fill(~valid[:, :, None], -torch.inf)
        sinks = sink.float()[None, None, :, None].expand(batch, seq, heads, 1)
        log_probs = torch.cat((local_logits, picked_logits, sinks), -1).log_softmax(-1)
        mass = log_probs[..., seq : seq + ids.size(-1)].exp().sum(2)
        target = mass / mass.sum(-1, keepdim=True).where(mass.sum(-1, keepdim=True) > 0, 1.0)
    keys = ki.float()[torch.arange(batch, device=qi.device)[:, None, None], ids.clamp_min(0).long()]
    dots = torch.einsum("brhd,brkd->brhk", qi.float(), keys)
    student = (dots.relu() * gates.float()[..., None]).sum(2).masked_fill(~valid, -torch.inf)
    empty = ~valid.any(-1, keepdim=True)
    log_p = student.masked_fill(empty, 0.0).log_softmax(-1)
    return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)).sum()


def compressed_scores_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    ratio: int,
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Unscaled indexer scores of every query against the completed compressed rows, ``-inf`` elsewhere.

    With ``bounds``, the rows outside ``[lo, hi)`` of each query are excluded as well.
    """
    scores = index_scores_torch(q, k, gates, 0, q.size(1), k.size(1), ratio, 1.0)
    if bounds is not None:
        lo, hi = bounds
        blocks = torch.arange(k.size(1), device=q.device)
        scores = scores.masked_fill((blocks < lo[:, None]) | (blocks >= hi[:, None]), -torch.inf)
    return scores
