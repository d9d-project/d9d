"""Eager fp32 references of the token-indexed sparse attention kernels."""

import torch


def _gather_rows(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Returns ``x[b, ids[b, r, c]]`` with zeros for padding: (batch, rows, count, *x.shape[2:])."""
    valid = (ids >= 0) & (ids < x.size(1))
    batches = torch.arange(x.size(0), device=x.device)[:, None, None]
    gathered = x[batches, ids.clamp(0, x.size(1) - 1).long()]
    return gathered.masked_fill(~valid.view(*valid.shape, *(1,) * (x.ndim - 2)), 0.0)


def _compute_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def selected_bias(bias: torch.Tensor, ids: torch.Tensor, heads: int, rows: torch.Tensor, seq: int) -> torch.Tensor:
    """Returns the bias of each selected key: (batch, rows, heads, count)."""
    batch = ids.size(0)
    bias = bias.reshape((1,) * (4 - bias.ndim) + bias.shape)
    full = bias.expand(batch, heads, bias.size(-2), seq).permute(0, 2, 1, 3)
    batches = torch.arange(batch, device=ids.device)[:, None, None, None]
    head_ids = torch.arange(heads, device=ids.device)[None, None, :, None]
    row_ids = rows[None, :, None, None] if bias.size(-2) > 1 else 0
    return full[batches, row_ids, head_ids, ids.clamp(0, seq - 1).long()[:, :, None, :]]


def indexed_attention_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | int,
    ids: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention of each query over its selected keys. A query without valid keys returns zeros.

    Args:
        q: Queries, (batch, seq_len, heads, dim).
        k: Keys, (batch, seq_len, kv_heads, dim).
        v: Values, (batch, seq_len, kv_heads, value_dim), or the number of leading key channels used as values.
        ids: Selected key positions, (batch, seq_len, count). Negative or out-of-range positions are padding.
        bias: Optional additive bias broadcast to (batch, heads, seq_len, seq_len).
        scale: Multiplier of the query-key dot products.
        rows: The query rows to compute; all rows by default.

    Returns:
        Outputs of the requested rows, (batch, rows, heads, value_dim), in float64 for float64 inputs and in
        fp32 otherwise.
    """
    _, seq, heads, _ = q.shape
    if isinstance(v, int):
        v = k[..., :v]
    rows = torch.arange(seq, device=q.device) if rows is None else rows
    kv_heads, dtype = k.size(2), _compute_dtype(q)
    ids = ids[:, rows]
    valid = (ids >= 0) & (ids < seq)
    query = q[:, rows].to(dtype).unflatten(2, (kv_heads, heads // kv_heads))
    keys, values = _gather_rows(k.to(dtype), ids), _gather_rows(v.to(dtype), ids)
    logits = torch.einsum("brkgd,brckd->brkgc", query, keys) * scale
    logits = logits.masked_fill(~valid[:, :, None, None], -torch.inf)
    if bias is not None:
        logits = logits + selected_bias(bias.to(dtype), ids, heads, rows, seq).unflatten(2, (kv_heads, -1))
    empty = logits.isneginf().all(-1, keepdim=True)
    probs = logits.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
    return torch.einsum("brkgc,brckd->brkgd", probs, values).flatten(2, 3)


def selected_dots_torch(q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Dot products of each query head with its selected keys, zero for padding: (batch, rows, heads, count)."""
    kv_heads = k.size(2)
    keys = _gather_rows(k.float(), ids)
    dots = torch.einsum("brkgd,brckd->brkgc", q.float().unflatten(2, (kv_heads, -1)), keys)
    return dots.flatten(2, 3)


def index_scores_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    start: int,
    rows: int,
    width: int,
    ratio: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    """Lightning indexer scores of query rows ``start:start + rows`` against the first ``width`` keys.

    The score is the gated sum over heads of the rectified, scaled query-key dot products. Key ``j`` is visible to
    the query at position ``p`` if ``j < (p + 1) // ratio``: the token itself, or a completed compressed window.

    Returns:
        Scores with ``-inf`` for invisible keys, (batch, rows, width).
    """
    scale = q.size(-1) ** -0.5 if scale is None else scale
    query = q[:, start : start + rows].float()
    dots = torch.einsum("brhd,bkd->brhk", query, k[:, :width].float()) * scale
    scores = (dots.relu() * weights[:, start : start + rows, :, None].float()).sum(2)
    positions = torch.arange(start, start + rows, device=q.device)
    invisible = torch.arange(width, device=q.device) >= (positions[:, None] + 1) // ratio
    return scores.masked_fill(invisible, -torch.inf)


def selected_kl_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    ids: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Summed KL from the head-averaged attention teacher to the indexer on the selected keys of a query chunk.

    The teacher of a query is the mean over attention heads with at least one visible key of the head's softmax
    over the selected keys. The student is the softmax of the gated indexer score, where a key that the bias masks
    for every head is excluded.

    Args:
        q: Index queries of the chunk, (batch, chunk, index_heads, dim).
        k: Index keys of the whole row, (batch, seq_len, dim).
        gates: Head gates of the chunk, (batch, chunk, index_heads).
        ids: Selected keys of the chunk, (batch, chunk, count), padded with ``-1``.
        teacher_q: Attention queries of the chunk, (batch, chunk, heads, teacher_dim).
        teacher_k: Attention keys of the whole row, (batch, seq_len, kv_heads, teacher_dim).
        bias: Optional additive bias broadcast to (batch, heads, chunk, seq_len).
        scale: Multiplier of the teacher dot products.

    Returns:
        The scalar KL summed over the queries of the chunk.
    """
    heads = teacher_q.size(2)
    valid = (ids >= 0) & (ids < k.size(1))
    with torch.no_grad():
        teacher = selected_dots_torch(teacher_q, teacher_k, ids) * scale
        if bias is not None:
            rows = torch.arange(ids.size(1), device=ids.device)
            head_bias = selected_bias(bias.float(), ids, heads, rows, k.size(1))
            teacher = teacher + head_bias
        teacher = teacher.masked_fill(~valid[:, :, None], -torch.inf)
        active = ~teacher.isneginf().all(-1, keepdim=True)
        probs = teacher.masked_fill(~active, 0.0).softmax(-1).masked_fill(~active, 0.0)
        target = probs.sum(2) / active.sum(2).clamp_min(1)
    keys = _gather_rows(k.float(), ids)
    dots = torch.einsum("brid,brcd->bric", q.float(), keys) * q.size(-1) ** -0.5
    student = (dots.relu() * gates.float()[..., None]).sum(2)
    if bias is not None:
        student = student + head_bias.amax(2)
    student = student.masked_fill(~valid, -torch.inf)
    empty = student.isneginf().all(-1, keepdim=True)
    log_p = student.masked_fill(empty, 0.0).log_softmax(-1)
    return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)).sum()


def pooled_teacher_logits_torch(
    q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor, starts: torch.Tensor, scale: float
) -> torch.Tensor:
    """Per-head logsumexp of the scaled dot products over the four tokens of each selected pool.

    Returns:
        (batch, rows, heads, count), ``-inf`` for padding.
    """
    tokens = starts[ids.clamp_min(0).long()][..., None] + torch.arange(4, device=q.device)
    keys = _gather_rows(k.float(), tokens.flatten(2)).unflatten(2, (ids.size(-1), 4))
    dots = torch.einsum("brhd,brcthd->brhct", q.float(), keys) * scale
    return dots.logsumexp(-1).masked_fill(ids[:, :, None] < 0, -torch.inf)
