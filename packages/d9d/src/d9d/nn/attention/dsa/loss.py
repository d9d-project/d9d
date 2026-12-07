from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from d9d_kernel.dsa.selected_kl import MAX_KL_KEYS, selected_kl, stream_selected_kl
from d9d_kernel.dsa.selected_scores import selected_dots
from torch.utils.checkpoint import checkpoint

from .selection import expand_attention_bias, query_key_dots, score_keys

if TYPE_CHECKING:
    from .lightning_indexer import LightningIndexer


_TARGET_PROBABILITY_BUDGET = 1 << 24


def indexer_kl_loss(
    indexer: LightningIndexer,
    hidden_states: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attention_scale: float,
    attention_mask: torch.Tensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    segments: torch.Tensor | None = None,
    selected_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes the mean indexer KL over full causal histories or selected keys.

    Returns:
        Scalar KL divergence. Fully masked query rows contribute zero.
    """
    batch, seq, heads, _ = query_states.shape
    bias = expand_attention_bias(attention_mask.detach() if attention_mask is not None else None, batch, heads, seq)
    q, k, weights = indexer.project(hidden_states, (position_embeddings[0].detach(), position_embeddings[1].detach()))
    return projected_indexer_kl_loss(
        (q, k, weights), query_states, key_states, attention_scale, bias, selected_indices, segments
    )


def projected_indexer_kl_loss(
    projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attention_scale: float,
    bias: torch.Tensor | None,
    selected_indices: torch.Tensor | None,
    segments: torch.Tensor | None = None,
) -> torch.Tensor:
    """Distils the detached attention distribution on the keys used by this forward pass.

    Returns:
        Mean KL divergence over batch and query positions.
    """
    q, k, weights = projections
    # All query chunks contribute to the same key gradient. Round only after summing them.
    k = k.float()
    batch, seq, heads, dim = query_states.shape
    kv_heads = key_states.size(2)
    positions = torch.arange(seq, device=q.device)
    groups = heads // kv_heads
    elements_per_query = max(heads, q.size(2)) * seq
    fused = (
        q.is_cuda
        and torch.version.hip is None
        and q.dtype in {torch.float16, torch.bfloat16}
        and torch.cuda.get_device_capability(q.device)[0] >= 8
        and max(dim, k.size(-1)) <= 256
        and not torch.are_deterministic_algorithms_enabled()
    )
    fused_kl = (
        fused
        and selected_indices is not None
        and (bias is None or not bias.requires_grad)
        and 0 < selected_indices.size(-1) <= MAX_KL_KEYS
    )
    if selected_indices is not None:
        per_key = max(heads, q.size(2)) if fused else max(kv_heads * dim, k.size(-1), heads, q.size(2))
        elements_per_query = selected_indices.size(2) * per_key
    # Fused KL saves one FP32 derivative per selected slot unless the layer exceeds its retention budget.
    checkpoint_fused = (
        fused_kl and selected_indices is not None and selected_indices.numel() > _TARGET_PROBABILITY_BUDGET
    )
    # Each checkpointed chunk accumulates a full-length key gradient. Larger chunks reduce those writes.
    budget = 4 * _TARGET_PROBABILITY_BUDGET if checkpoint_fused else _TARGET_PROBABILITY_BUDGET
    chunk = max(1, budget // max(1, batch * elements_per_query))
    if (
        checkpoint_fused
        and selected_indices is not None
        and batch == 1
        and bias is None
        and q.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in (q, k, weights))
    ):
        return stream_selected_kl(q, k, weights, selected_indices, query_states, key_states, attention_scale, chunk)
    batches = torch.arange(batch, device=q.device)[:, None, None]

    @torch.autocast(device_type=q.device.type, enabled=False)
    def chunk_loss(q_chunk: torch.Tensor, all_keys: torch.Tensor, gates: torch.Tensor, start: int) -> torch.Tensor:
        end = start + q_chunk.size(1)
        teacher_queries = query_states[:, start:end]
        grouped_queries = teacher_queries.unflatten(2, (kv_heads, groups))
        if selected_indices is None:
            causal = positions > positions[start:end, None]
            if segments is not None:
                causal = causal | (segments != segments[start:end, None])
            scores = score_keys(q_chunk, all_keys, gates).masked_fill(causal, -torch.inf)
            with torch.no_grad():
                queries = grouped_queries.permute(0, 2, 3, 1, 4).flatten(2, 3)
                dots = query_key_dots(queries, key_states.transpose(1, 2))
                logits = dots.reshape(batch, heads, end - start, seq) * attention_scale
                logits.masked_fill_(causal, -torch.inf)
            chunk_bias = None if bias is None else bias[:, :, start:end]
        else:
            ids = selected_indices[:, start:end]
            if fused_kl:
                selected_bias = None if bias is None else bias.expand(batch, heads, seq, seq)[:, :, start:end]
                return selected_kl(
                    q_chunk, all_keys, gates, ids, teacher_queries, key_states, selected_bias, attention_scale
                )
            safe = ids.long().clamp(0, seq - 1)
            if fused:
                dots = selected_dots(q_chunk, all_keys.unsqueeze(2), ids)
                with torch.no_grad():
                    logits = selected_dots(teacher_queries, key_states, ids).transpose(1, 2) * attention_scale
            else:
                dots = query_key_dots(q_chunk, all_keys[batches, safe])
                with torch.no_grad():
                    keys = key_states[batches, safe].transpose(2, 3)
                    logits = query_key_dots(grouped_queries, keys).flatten(2, 3).transpose(1, 2) * attention_scale
            scores = ((dots * k.size(-1) ** -0.5).relu() * gates.unsqueeze(-1)).sum(dim=2)
            invalid = (ids < 0) | (ids >= seq)
            scores = scores.masked_fill(invalid, -torch.inf)
            logits.masked_fill_(invalid[:, None], -torch.inf)
            chunk_bias = None
            if bias is not None:
                chunk_bias = (
                    bias.expand(batch, heads, seq, seq)[:, :, start:end]
                    .gather(-1, safe[:, None].expand(-1, heads, -1, -1))
                    .masked_fill(invalid[:, None], 0.0)
                )
        return _kl_sum(scores, logits, chunk_bias)

    loss = q.new_zeros((), dtype=torch.float32)
    recompute = torch.is_grad_enabled() and (checkpoint_fused or (not fused_kl and chunk < seq))
    for start in range(0, seq, chunk):
        args = (q[:, start : start + chunk], k, weights[:, start : start + chunk], start)
        loss = loss + (
            checkpoint(chunk_loss, *args, use_reentrant=False, preserve_rng_state=False)
            if recompute
            else chunk_loss(*args)
        )
    return loss / (batch * seq)


def _kl_sum(scores: torch.Tensor, logits: torch.Tensor, chunk_bias: torch.Tensor | None) -> torch.Tensor:
    if chunk_bias is not None:
        scores = scores + chunk_bias.amax(dim=1)
        with torch.no_grad():
            logits += chunk_bias
    with torch.no_grad():
        empty_heads = logits.isneginf().all(dim=-1, keepdim=True)
        probs = logits.masked_fill(empty_heads, 0).softmax(-1).masked_fill_(empty_heads, 0)
        target = probs.sum(dim=1) / (~empty_heads).sum(dim=1).clamp_min(1)
    empty = scores.isneginf().all(dim=-1, keepdim=True)
    log_probs = scores.masked_fill(empty, 0).log_softmax(-1).masked_fill(target == 0, 0)
    return (torch.special.xlogy(target, target) - target * log_probs).sum()
