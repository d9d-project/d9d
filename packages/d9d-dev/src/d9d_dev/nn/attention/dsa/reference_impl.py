"""Eager references of DeepSeek sparse attention, written from the DeepSeek-V3.2 equations."""

import torch
import torch.nn.functional as F
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention


def rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies half-split RoPE to the leading ``cos.size(-1)`` channels of the states.

    Shape of ``x``: ``(batch, seq_len, num_heads, head_dim)``.
    """
    width = cos.size(-1)
    rope, rest = x[..., :width], x[..., width:]
    first, second = rope.chunk(2, dim=-1)
    rotated = rope * cos[:, :, None] + torch.cat((-second, first), -1) * sin[:, :, None]
    return torch.cat((rotated, rest), -1)


def index_scores(
    layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    heads: int,
    dim: int,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes the indexer scores (DeepSeek-V3.2, Eq. 1) of the query ``rows`` (all by default) against every key.

    ``I[t, s] = sum_j w[t, j] * ReLU(q[t, j] . k[s] / sqrt(d))`` with ``w = W_w x / sqrt(heads)``. The queries
    project the query bottleneck of MLA, or ``x`` without one. The keys pass a LayerNorm.

    Returns:
        The scores. Shape: ``(batch, num_rows, seq_len)``.
    """
    indexer = layer.indexer
    rows = torch.arange(x.size(1), device=x.device) if rows is None else rows
    query_inputs = layer.attention.project_query_latent(x) if isinstance(layer, MultiHeadLatentSparseAttention) else x
    q = F.linear(query_inputs[:, rows], indexer.q_proj.weight).unflatten(-1, (heads, dim))
    norm = indexer.k_norm
    k = F.layer_norm(F.linear(x, indexer.k_proj.weight), (dim,), norm.weight, norm.bias, norm.eps).unsqueeze(2)
    q, k = rotate_half(q, rope[0][:, rows], rope[1][:, rows]), rotate_half(k, *rope).squeeze(2)
    weights = F.linear(x[:, rows], indexer.weights_proj.weight) * heads**-0.5
    dots = torch.einsum("bthd,bsd->bths", q, k) * dim**-0.5
    return (dots.relu() * weights[..., None]).sum(2)


def allowed_keys(
    seq: int,
    device: torch.device,
    segments: torch.Tensor | None,
    bias: torch.Tensor | None,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Returns the keys that each query may attend to: causal, in its document, and not masked for every head.

    Returns:
        A boolean mask of the query ``rows`` (all by default). Its ``batch`` is 1 without a bias.
        Shape: ``(batch, num_rows, seq_len)``.
    """
    positions = torch.arange(seq, device=device)
    rows = positions if rows is None else rows
    allowed = (positions[None, :] <= rows[:, None])[None]
    if segments is not None:
        allowed = allowed & (segments[None, :] == segments[rows, None])[None]
    if bias is not None:
        allowed = allowed & ~bias[:, :, rows].isneginf().all(1)
    return allowed


def selection_mask(indices: torch.Tensor, seq: int) -> torch.Tensor:
    """Turns selected key indices padded with ``-1`` into a boolean mask.

    Returns:
        The mask of the selected keys. Shape: ``(batch, seq_len, seq_len)``.
    """
    mask = torch.zeros((*indices.shape[:2], seq + 1), device=indices.device, dtype=torch.bool)
    mask.scatter_(-1, indices.long().masked_fill(indices < 0, seq), True)
    return mask[..., :seq]


def attention_logits(
    layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    bias: torch.Tensor | None,
    rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Projects the dense attention of the layer for the query ``rows`` (all by default).

    Returns:
        The scaled logits plus the bias of the given rows, and the values. Shapes:
        ``(batch, num_heads, num_rows, seq_len)`` and ``(batch, seq_len, num_heads, v_head_dim)``.
    """
    q, k, v = layer.attention.project_query_key_value(x, rope)
    if rows is not None:
        q = q[:, rows]
        bias = None if bias is None else bias[:, :, rows]
    groups = q.size(2) // k.size(2)
    k, v = k.repeat_interleave(groups, 2), v.repeat_interleave(groups, 2)
    logits = torch.einsum("bthd,bshd->bhts", q, k) * layer.attention.scaling
    return (logits if bias is None else logits + bias), v


def sparse_attention(
    layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    keys: torch.Tensor,
    bias: torch.Tensor | None,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes softmax attention of the query ``rows`` (all by default) over ``keys`` and the output projection.

    ``keys`` is a boolean mask of shape ``(batch, num_rows, seq_len)``. A query without any key returns zeros before
    the output projection.
    """
    logits, v = attention_logits(layer, x, rope, bias, rows)
    logits = logits.masked_fill(~keys[:, None], -torch.inf)
    empty = logits.isneginf().all(-1, keepdim=True)
    probs = logits.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
    out = torch.einsum("bhts,bshd->bthd", probs, v).flatten(2)
    if isinstance(layer, GroupedQuerySparseAttention) and layer.attention.gate_proj is not None:
        out = out * torch.sigmoid(layer.attention.gate_proj(x if rows is None else x[:, rows]))
    return layer.attention.o_proj(out)


def indexer_kl(
    scores: torch.Tensor,
    logits: torch.Tensor,
    keys: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Returns the mean KL over queries from the attention distribution to the indexer distribution on ``keys``.

    The target averages over the heads with at least one visible key the softmax of the detached attention logits.
    The indexer scores also receive the largest bias over the heads. A query without keys contributes zero.

    Args:
        scores: Indexer scores. Shape: ``(batch, seq_len, seq_len)``.
        logits: Attention logits including the bias. Shape: ``(batch, num_heads, seq_len, seq_len)``.
        keys: The keys of each query. Shape: ``(batch, seq_len, seq_len)``.
        bias: The additive attention bias, or ``None``. Shape: ``(batch, num_heads, seq_len, seq_len)``.
    """
    with torch.no_grad():
        teacher = logits.detach().masked_fill(~keys[:, None], -torch.inf)
        active = ~teacher.isneginf().all(-1, keepdim=True)
        probs = teacher.masked_fill(~active, 0.0).softmax(-1).masked_fill(~active, 0.0)
        target = probs.sum(1) / active.sum(1).clamp_min(1)
    if bias is not None:
        scores = scores + bias.amax(1)
    scores = scores.masked_fill(~keys, -torch.inf)
    empty = scores.isneginf().all(-1, keepdim=True)
    log_p = scores.masked_fill(empty, 0.0).log_softmax(-1)
    kl = torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)
    return kl.sum() / scores.shape[:2].numel()


def pool_kl(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    blocks: torch.Tensor,
    starts: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Returns the mean KL from the teacher's attention mass on each selected pool to the indexer's distribution."""
    total = q.new_zeros((), dtype=torch.float32)
    seq = q.size(1)
    for start in range(0, seq, 1024):
        rows = slice(start, start + 1024)
        ids = blocks[0, rows]
        valid = ids >= 0
        safe = ids.clamp_min(0).long()
        dots = torch.einsum("rhd,rcd->rhc", q[0, rows].float(), k[0].float()[safe])
        scores = (dots.relu() * weights[0, rows, :, None].float()).sum(1) * q.size(-1) ** -0.5
        with torch.no_grad():
            tokens = starts[safe][..., None] + torch.arange(4)
            logits = torch.einsum("rhd,rcthd->rhct", teacher_q[0, rows].float(), teacher_k[0].float()[tokens]) * scale
            logits = logits.masked_fill(~valid[:, None, :, None], -torch.inf).flatten(2)
            empty = logits.isneginf().all(-1, keepdim=True)
            probs = logits.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
            target = probs.unflatten(-1, (-1, 4)).sum(-1).mean(1)
        log_p = scores.masked_fill(~valid, -torch.inf).masked_fill(~valid.any(-1, keepdim=True), 0.0).log_softmax(-1)
        total = total + (torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)).sum()
    return total / seq
