"""Distillation of a compressed indexer from the shared-KV attention distribution."""

import torch
from torch.utils.checkpoint import checkpoint

from ..dsa.selected_kl import MAX_KL_KEYS, gated_kl_from_logits
from ..dsa.selected_scores import selected_dots, supports_selected_dots

_SAVED_SCORE_ELEMENTS = 1 << 27


def compressed_indexer_kl(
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
    """Distills the attention teacher on the selected compressed summaries.

    The teacher is the attention probability of each selected summary, summed over the heads and renormalized over
    the selected summaries. It receives no gradient.

    Args:
        qi: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        ki: Index keys of the compressed blocks. Shape: ``(batch, num_blocks, index_head_dim)``.
        gates: Weight of each index head. Shape: ``(batch, seq_len, index_heads)``.
        ids: Selected compressed blocks. The loss skips negative and out-of-range IDs.
            Shape: ``(batch, seq_len, count)``.
        main_q: Attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        local: Shared key-value rows of the tokens. Shape: ``(batch, seq_len, head_dim)``.
        compressed: Shared key-value rows of the compressed blocks. Shape: ``(batch, num_blocks, head_dim)``.
        sink: Logit of the softmax sink of each head. Shape: ``(heads,)``.
        window: Number of most recent tokens that each query attends to, including itself.

    Returns:
        The summed KL over queries; a query without selected summaries contributes zero.

    Raises:
        ValueError: If the projections, integer indices, gates or sink have incompatible shapes or devices.
    """
    b, n, heads, dim = qi.shape
    if (
        ki.ndim != 3
        or ki.size(0) != b
        or ki.size(-1) != dim
        or gates.shape != qi.shape[:3]
        or main_q.ndim != 4
        or main_q.shape[:2] != (b, n)
        or local.shape != (b, n, main_q.size(-1))
        or compressed.shape != (b, ki.size(1), main_q.size(-1))
        or sink.shape != (main_q.size(2),)
        or ids.ndim != 3
        or ids.shape[:2] != (b, n)
        or ids.dtype not in {torch.int32, torch.int64}
        or min(heads, dim, main_q.size(2), main_q.size(-1), window) <= 0
        or any(x.device != qi.device for x in (ki, gates, ids, main_q, local, compressed, sink))
    ):
        raise ValueError(
            "Expected qi of shape (batch, seq_len, index_heads, index_head_dim), ki of shape "
            "(batch, num_blocks, index_head_dim), gates of shape (batch, seq_len, index_heads), integer ids of shape "
            "(batch, seq_len, count), main_q of shape (batch, seq_len, heads, head_dim), local of shape "
            "(batch, seq_len, head_dim), compressed of shape (batch, num_blocks, head_dim), sink of shape (heads,), "
            f"a positive window and all tensors on one device, got qi ({tuple(qi.shape)}), ki ({tuple(ki.shape)}), "
            f"gates ({tuple(gates.shape)}), ids ({tuple(ids.shape)}, {ids.dtype}), main_q ({tuple(main_q.shape)}), "
            f"local ({tuple(local.shape)}), compressed ({tuple(compressed.shape)}), sink ({tuple(sink.shape)}) "
            f"and window ({window})."
        )
    if not ids.numel() or not ki.size(1):
        return qi.flatten()[:0].float().sum() + ki.flatten()[:0].float().sum() + gates.flatten()[:0].float().sum()
    per_key = max(main_q.size(2), qi.size(2))
    if not supports_selected_dots(main_q) or not supports_selected_dots(qi):
        per_key = max(per_key, main_q.size(-1), qi.size(-1))
    pos = torch.arange(n, device=qi.device, dtype=torch.int32)
    ki = ki.float()
    fused = qi.dtype == torch.bfloat16 and supports_selected_dots(qi) and ids.size(-1) <= MAX_KL_KEYS
    # Larger fused chunks amortize accumulation into the same full-length key gradient.
    budget = 1 << (25 if fused else 22)
    kl_step = max(1, budget // (b * (ids.size(-1) + window) * per_key))
    # Bound the saved fp32 score gradients to 512 MiB per segment.
    checkpoint_chunks = torch.is_grad_enabled() and (not fused or ids.numel() > _SAVED_SCORE_ELEMENTS)
    total = qi.new_zeros((), dtype=torch.float32)

    def loss_chunk(start: int, end: int) -> torch.Tensor:
        selected = ids[:, start:end]
        rows = pos[start:end]
        query, weights = qi[:, start:end], gates[:, start:end]
        with torch.no_grad(), torch.autocast(qi.device.type, enabled=False):
            window_ids = rows[:, None] - min(n, window) + 1 + pos[: min(n, window)]
            tq = main_q[:, start:end]
            scale = tq.size(-1) ** -0.5
            a = (selected_dots(tq, local.unsqueeze(2), window_ids.expand(b, -1, -1)) * scale).masked_fill(
                window_ids[:, None, :] < 0, -torch.inf
            )
            invalid = (selected < 0) | (selected >= ki.size(1))
            c = (selected_dots(tq, compressed.unsqueeze(2), selected) * scale).masked_fill(
                invalid[:, :, None], -torch.inf
            )
            normal = torch.cat((a, c, sink.float().expand_as(a[..., 0]).unsqueeze(-1)), -1).logsumexp(-1, keepdim=True)
            target = (c - normal).logsumexp(2)
        if fused:
            # Conditioning on zero teacher mass is undefined. Padding is ignored by the reducer.
            target.masked_fill_(target.isneginf().all(-1, keepdim=True), torch.nan)
            return gated_kl_from_logits(query, ki, weights, selected, target)
        with torch.no_grad():
            empty = invalid.all(-1, keepdim=True)
            target = target.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
        with torch.autocast(qi.device.type, enabled=False):
            dots = selected_dots(query, ki.unsqueeze(2), selected)
            scores = (dots.relu() * weights.float().unsqueeze(-1)).sum(2)
            logp = scores.masked_fill(invalid, -torch.inf).masked_fill(empty, 0.0).log_softmax(-1)
            return (torch.special.xlogy(target, target) - target * logp.masked_fill(target == 0, 0.0)).sum()

    for start in range(0, n, kl_step):
        end = min(n, start + kl_step)
        if checkpoint_chunks:
            total = total + checkpoint(loss_chunk, start, end, use_reentrant=False, preserve_rng_state=False)
        else:
            total = total + loss_chunk(start, end)
    return total
