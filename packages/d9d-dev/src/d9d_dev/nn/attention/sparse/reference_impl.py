"""Pure PyTorch fp32 reference implementations for sparse attention layer tests."""

import torch
import torch.nn.functional as F
from d9d.nn.attention import (
    GroupedQuerySparseAttention,
    LightningIndexer,
    MultiHeadLatentSparseAttention,
    VarlenMetadata,
)


def _segment_causal_mask(seq_len: int, varlen: VarlenMetadata | None, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device)
    allowed = pos[None, :] <= pos[:, None]
    if varlen is not None:
        seg = varlen.segment_ids(seq_len)
        allowed = allowed & (seg[None, :] == seg[:, None])
    return allowed


def _index_scores(
    indexer: LightningIndexer,
    hidden_states: torch.Tensor,
    query_inputs: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    queries, keys, weights = indexer(hidden_states.detach(), query_inputs.detach(), rope)
    dots = torch.einsum("bshd,bkd->bshk", queries.float(), keys.float()) * keys.shape[-1] ** -0.5
    return (weights.float().unsqueeze(-1) * dots.relu()).sum(dim=2)


def reference_dsa_forward(
    layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    varlen: VarlenMetadata | None = None,
    *,
    routing_layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention | None = None,
    warmup: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Computes attention and indexer KL in fp32 with an explicit dense selection mask."""
    batch, seq, _ = hidden_states.shape
    allowed = _segment_causal_mask(seq, varlen, hidden_states.device).unsqueeze(0)
    if isinstance(layer, GroupedQuerySparseAttention):
        q, k, v = layer.projections(hidden_states, position_embeddings)
        query_inputs = hidden_states
    else:
        projections = layer.projections(hidden_states, position_embeddings, absorb=False)
        q, k, v = projections.query, projections.key, projections.value
        query_inputs = projections.query_latent

    assert isinstance(layer.indexer, LightningIndexer)
    scores = _index_scores(layer.indexer, hidden_states, query_inputs, position_embeddings)
    top_k = layer.indexer.top_k
    history = seq if varlen is None else varlen.max_seqlen
    if not warmup and top_k < history:
        # Preserve bf16 rounding before ranking. A small change near the cutoff can select a different token.
        assert routing_layer is not None
        assert isinstance(routing_layer.indexer, LightningIndexer)
        with torch.no_grad():
            dtype = routing_layer.indexer.q_proj.weight.dtype
            x = hidden_states.to(dtype)
            rope = (position_embeddings[0].to(dtype), position_embeddings[1].to(dtype))
            queries = x
            if isinstance(routing_layer, MultiHeadLatentSparseAttention):
                queries = routing_layer.projections(x, rope, absorb=False).query_latent
            ranking = _index_scores(routing_layer.indexer, x, queries, rope)
            indices = ranking.masked_fill(~allowed, -torch.inf).topk(top_k, sorted=False).indices
            selected = torch.zeros_like(ranking, dtype=torch.bool).scatter_(-1, indices, True)
            allowed = allowed & selected

    groups = q.shape[2] // k.shape[2]
    keys = k.repeat_interleave(groups, dim=2)
    logits = torch.einsum("bshd,bthd->bhst", q, keys) * q.shape[-1] ** -0.5
    probs = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(dim=-1)
    target = probs.detach().mean(dim=1)
    log_probs = scores.masked_fill(~allowed, -torch.inf).log_softmax(dim=-1)
    kl = F.kl_div(log_probs.masked_fill(~allowed, 0.0), target, reduction="sum") / (batch * seq)
    if warmup:
        return None, kl

    values = v.repeat_interleave(groups, dim=2)
    attn_out = torch.einsum("bhst,bthd->bshd", probs, values).flatten(2)
    if isinstance(layer, GroupedQuerySparseAttention) and layer.gate_proj is not None:
        attn_out = attn_out * torch.sigmoid(layer.gate_proj(hidden_states))
    return layer.o_proj(attn_out), kl
