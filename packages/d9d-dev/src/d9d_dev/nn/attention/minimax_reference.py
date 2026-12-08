"""An eager reference of MiniMax sparse attention with per-KV-group block routing."""

import torch
import torch.nn.functional as F
from d9d.nn.attention import MiniMaxSparseAttention


def minimax_reference(
    layer: MiniMaxSparseAttention,
    fp32_layer: MiniMaxSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    block: int,
    count: int,
    dim: int,
    dense: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes MiniMax sparse attention on documents of the given lengths packed into one row.

    Blocks of ``block`` tokens start at each document start. Each KV group routes on its own index query: a block's
    score is the largest dot product of the query with the block's index keys. A query attends to its own block and
    the ``count - 1`` best earlier blocks, up to itself. With ``dense``, it attends to its whole causal history. The
    indexer target of a group is the head-mean of its attention probabilities over the attended tokens, and the
    student is the softmax of the scaled index dot products over the same tokens.

    Args:
        layer: The layer; its index projections, in the layer dtype, decide the selection.
        fp32_layer: An fp32 copy of the layer that computes the attention and the KL.

    Returns:
        The output in fp32 and the KL averaged over the queries and KV groups.
    """
    batch, seq, _ = x.shape
    kv_heads = layer.index_q_proj.out_features // dim
    position = torch.arange(seq, device=x.device)
    document = torch.cat([torch.full((n,), i, device=x.device) for i, n in enumerate(lengths)])
    begin = torch.tensor([0, *lengths], device=x.device).cumsum(0)[:-1][document]
    local = position - begin
    causal = (position[None, :] <= position[:, None]) & (document[None, :] == document[:, None])
    if dense:
        tokens = causal.expand(batch, kv_heads, -1, -1)
    else:
        dtype = layer.index_q_proj.weight.dtype
        with torch.no_grad():
            low = x.detach().to(dtype)
            iq = F.linear(low, layer.index_q_proj.weight).unflatten(-1, (kv_heads, dim))
            ik = F.linear(low, layer.index_k_proj.weight)
            dots = torch.einsum("btgd,bsd->bgts", iq.float(), ik.float())
        key_block = local // block
        blocks = -(-max(lengths) // block)
        # members[t, j, s]: token s is in block j of the document of query t.
        members = (document[None, None, :] == document[:, None, None]) & (
            key_block[None, None, :] == torch.arange(blocks, device=x.device)[None, :, None]
        )
        maxima = dots[..., None, :].masked_fill(~members, -torch.inf).amax(-1)
        earlier = torch.arange(blocks, device=x.device)[None, :] < key_block[:, None]
        maxima = maxima.masked_fill(~earlier, -torch.inf)
        top = maxima.topk(min(count - 1, blocks), dim=-1)
        chosen = torch.zeros_like(maxima, dtype=torch.bool).scatter_(-1, top.indices, ~top.values.isneginf())
        tokens = chosen.gather(-1, key_block.expand(*chosen.shape[:-1], -1)) & causal
        same_block = (key_block[None, :] == key_block[:, None]) & causal
        tokens = tokens | same_block

    rope32 = tuple(t.float() for t in rope)
    q, k, v = fp32_layer.attention.project_query_key_value(x.float(), rope32)
    group = q.size(2) // kv_heads
    q = q.unflatten(2, (kv_heads, group))
    logits = torch.einsum("btgnd,bsgd->bgnts", q, k) * fp32_layer.attention.scaling
    probs = logits.masked_fill(~tokens[:, :, None], -torch.inf).softmax(-1)
    out = torch.einsum("bgnts,bsgd->btgnd", probs, v).flatten(2)
    out = fp32_layer.attention.o_proj(out)

    with torch.no_grad():
        target = probs.mean(2)
    x32 = x.detach().float()
    iq = F.linear(x32, fp32_layer.index_q_proj.weight).unflatten(-1, (kv_heads, dim))
    ik = F.linear(x32, fp32_layer.index_k_proj.weight)
    student = torch.einsum("btgd,bsd->bgts", iq, ik) * dim**-0.5
    log_p = student.masked_fill(~tokens, -torch.inf).log_softmax(-1)
    kl = torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)
    return out, kl.sum() / (batch * seq * kv_heads)
