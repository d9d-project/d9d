"""Pure PyTorch fp32 reference implementations for sparse attention layer tests."""

import torch
import torch.nn.functional as F
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention, VarlenMetadata
from d9d.nn.attention.sparse.lightning_indexer import LightningIndexer


def _segment_causal_mask(seq_len: int, varlen: VarlenMetadata | None, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device)
    allowed = pos[None, :] <= pos[:, None]
    if varlen is not None:
        seg = varlen.segment_ids(seq_len)
        allowed = allowed & (seg[None, :] == seg[:, None])
    return allowed


def _kl_reference(student_scores: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        empty_h = teacher_logits.isneginf().all(dim=-1, keepdim=True)
        probs = teacher_logits.masked_fill(empty_h, 0.0).softmax(dim=-1).masked_fill(empty_h, 0.0)
        target = probs.sum(dim=1) / (~empty_h).sum(dim=1).clamp_min(1)
    empty_s = student_scores.isneginf().all(dim=-1, keepdim=True)
    log_p = student_scores.masked_fill(empty_s, 0.0).log_softmax(dim=-1).masked_fill(target.eq(0), 0.0)
    denom = student_scores.shape[0] * student_scores.shape[1]
    return (torch.special.xlogy(target, target) - target * log_p).sum() / denom


def reference_dsa_forward(
    layer: GroupedQuerySparseAttention | MultiHeadLatentSparseAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    varlen: VarlenMetadata | None = None,
    *,
    warmup: bool = False,
    selected_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Computes fp32 reference output and indexer KL loss for DSA layers."""
    batch, seq, _ = hidden_states.shape
    allowed = _segment_causal_mask(seq, varlen, hidden_states.device)
    x_det = hidden_states.detach()
    rope_det = (position_embeddings[0].detach(), position_embeddings[1].detach())

    if isinstance(layer, GroupedQuerySparseAttention):
        q, k, v = layer.projections(hidden_states, position_embeddings)
        query_inputs = x_det
        scale = q.shape[-1] ** -0.5
    else:
        proj = layer.projections(hidden_states, position_embeddings, absorb=False)
        q, k, v = proj.query, proj.key, proj.value
        query_inputs = proj.query_latent.detach()
        scale = q.shape[-1] ** -0.5

    assert isinstance(layer.indexer, LightningIndexer)
    iq, ik, iw = layer.indexer(x_det, query_inputs, rope_det)
    idx_scale = ik.shape[-1] ** -0.5
    dots = torch.einsum("bshd,bkd->bshk", iq.float(), ik.float()) * idx_scale
    full_scores = (iw.float().unsqueeze(-1) * F.relu(dots)).sum(dim=2).masked_fill(~allowed, -torch.inf)

    kv_heads = k.shape[2]
    groups = q.shape[2] // kv_heads
    with torch.no_grad():
        tq = q.detach().float().unflatten(2, (kv_heads, groups))
        tk = k.detach().float()
        full_teacher = (torch.einsum("bskgd,btkd->bkgst", tq, tk).flatten(1, 2) * scale).masked_fill(
            ~allowed, -torch.inf
        )

    if warmup:
        return None, _kl_reference(full_scores, full_teacher)

    history = seq if varlen is None else varlen.max_seqlen
    top_k = layer.indexer.top_k
    if top_k < history:
        if selected_indices is None:
            vals, ids = full_scores.detach().topk(top_k, dim=-1, sorted=False)
            valid = ~vals.isneginf()
        else:
            ids = selected_indices.long()
            valid = (ids >= 0) & (ids < seq)
        safe = ids.clamp(0, seq - 1)
        counts = torch.zeros((batch, seq, seq), device=q.device, dtype=torch.int32)
        counts.scatter_add_(-1, safe, valid.to(torch.int32))
        sel_mask = counts > 0

        sel_scores = full_scores.gather(-1, safe).masked_fill(~valid, -torch.inf)
        sel_teacher = full_teacher.gather(-1, safe[:, None].expand(-1, q.shape[2], -1, -1)).masked_fill(
            ~valid[:, None], -torch.inf
        )
        kl = _kl_reference(sel_scores, sel_teacher)
    else:
        sel_mask = allowed.unsqueeze(0).expand(batch, -1, -1)
        kl = _kl_reference(full_scores, full_teacher)

    attn_logits = (
        torch.einsum("bskgd,btkd->bkgst", q.float().unflatten(2, (kv_heads, groups)), k.float()).flatten(1, 2) * scale
    )
    attn_logits = attn_logits.masked_fill(~sel_mask[:, None], -torch.inf)
    attn_probs = attn_logits.softmax(dim=-1)
    attn_out = (
        torch.einsum(
            "bkgst,btkv->bskgv",
            attn_probs.unflatten(1, (kv_heads, groups)),
            v.float(),
        )
        .reshape(batch, seq, -1)
        .to(q.dtype)
    )
    if isinstance(layer, GroupedQuerySparseAttention) and layer.gate_proj is not None:
        attn_out = attn_out * torch.sigmoid(layer.gate_proj(hidden_states))
    return layer.o_proj(attn_out), kl
