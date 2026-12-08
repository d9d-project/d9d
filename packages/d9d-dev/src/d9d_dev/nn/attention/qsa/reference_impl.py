"""An eager reference of Qwen sparse attention over four-token blocks."""

import torch
import torch.nn.functional as F
from d9d.nn.attention import QwenSparseAttention

from d9d_dev.nn.attention.dsa.reference_impl import rotate_half


def index_scores(
    layer: QwenSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    starts: torch.Tensor,
    heads: int,
    dim: int,
) -> torch.Tensor:
    """Computes the block scores of every query against the blocks that start at ``starts``.

    The key of a block is the RMS-normalized mean of its four index keys, rotated at the block start. A score is the
    sum over index heads of the rectified dot products with the normalized, rotated index queries. The projections
    round like the layer in the dtype of ``x``, so that the selection does not depend on rounding.

    Returns:
        The block scores. Shape: ``(batch, seq_len, num_blocks)``.
    """
    q = F.linear(x, layer.index_q_proj.weight).unflatten(-1, (heads, dim))
    q = F.rms_norm(q, (dim,), layer.index_q_norm.weight, layer.index_q_norm.eps)
    k = F.linear(x, layer.index_k_proj.weight)
    members = starts[:, None] + torch.arange(4, device=x.device)
    pooled = k[:, members].float().mean(2).to(k.dtype)
    pooled = F.rms_norm(pooled, (dim,), layer.index_k_norm.weight, layer.index_k_norm.eps)
    cos, sin = (t.to(x.dtype) for t in rope)
    q = rotate_half(q, cos, sin)
    pooled = rotate_half(pooled.unsqueeze(2), cos[:, starts], sin[:, starts]).squeeze(2)
    return torch.einsum("bthd,bkd->bthk", q.float(), pooled.float()).relu().sum(2)


def qsa_reference(
    layer: QwenSparseAttention,
    fp32_layer: QwenSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    count: int | None,
    heads: int,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes QSA on documents of the given lengths packed into one row.

    Each query attends to the ``count`` top-scoring complete blocks of its document (all of them if ``count`` is
    ``None``) and to the tokens after the last complete block, up to itself. The indexer target is the head-mean of the
    attention probabilities, max-pooled over the four tokens of each selected block and normalized.

    Args:
        layer: The layer; its index projections, in the layer dtype, decide the selection.
        fp32_layer: An fp32 copy of the layer that computes the attention and the KL.

    Returns:
        The output in fp32 and the KL averaged over the queries.
    """
    batch, seq, _ = x.shape
    first = torch.tensor([0, *lengths], device=x.device).cumsum(0)[:-1].tolist()
    starts = torch.cat([f + 4 * torch.arange(n // 4, device=x.device) for f, n in zip(first, lengths, strict=True)])
    with torch.no_grad():
        dtype = layer.index_q_proj.weight.dtype
        scores = index_scores(layer, x.detach().to(dtype), tuple(t.to(dtype) for t in rope), starts, heads, dim)
    owner = torch.cat([torch.full((n // 4,), i, device=x.device) for i, n in enumerate(lengths)])
    document = torch.cat([torch.full((n,), i, device=x.device) for i, n in enumerate(lengths)])
    position = torch.arange(seq, device=x.device)
    begin = torch.tensor(first, device=x.device)[document]
    closed = (position - begin + 1) // 4
    # A block is visible if it lies in the query's document and ends at or before the query.
    visible = (owner[None, :] == document[:, None]) & (starts[None, :] + 3 <= position[:, None])
    scores = scores.masked_fill(~visible, -torch.inf)
    if count is None:
        chosen = visible.expand(batch, -1, -1)
    else:
        top = scores.topk(min(count, scores.size(-1)), dim=-1).indices
        chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True) & visible
    tokens = torch.zeros(batch, seq, seq, device=x.device, dtype=torch.bool)
    block_tokens = (starts[:, None] + torch.arange(4, device=x.device)).flatten()
    tokens[..., block_tokens] = chosen.repeat_interleave(4, -1)
    tail = (position[None, :] >= (begin + 4 * closed)[:, None]) & (position[None, :] <= position[:, None])
    tokens |= tail

    q, k, v = fp32_layer.attention.project_query_key_value(x.float(), tuple(t.float() for t in rope))
    groups = q.size(2) // k.size(2)
    k, v = k.repeat_interleave(groups, 2), v.repeat_interleave(groups, 2)
    logits = torch.einsum("bthd,bshd->bhts", q, k) * fp32_layer.attention.scaling
    probs = logits.masked_fill(~tokens[:, None], -torch.inf).softmax(-1)
    out = torch.einsum("bhts,bshd->bthd", probs, v).flatten(2)
    if fp32_layer.attention.gate_proj is not None:
        out = out * torch.sigmoid(fp32_layer.attention.gate_proj(x.float()))
    out = fp32_layer.attention.o_proj(out)

    with torch.no_grad():
        pooled = probs.mean(1)[..., block_tokens].unflatten(-1, (-1, 4)).amax(-1).masked_fill(~chosen, 0.0)
        total = pooled.sum(-1, keepdim=True)
        target = pooled / total.where(total > 0, 1.0)
    rope_fp32 = tuple(t.float() for t in rope)
    student = index_scores(fp32_layer, x.detach().float(), rope_fp32, starts, heads, dim)
    student = student.masked_fill(~chosen, -torch.inf)
    empty = ~chosen.any(-1, keepdim=True)
    log_p = student.masked_fill(empty, 0.0).log_softmax(-1)
    kl = torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)
    return out, kl.sum() / (batch * seq)
