from dataclasses import replace
from itertools import pairwise

import torch
import torch.nn.functional as F
from d9d_kernel.dsa import IndexedKeys
from torch.nn.attention import SDPBackend, sdpa_kernel

from .sdpa import AttentionWindow
from .types import VarlenMetadata


def selected_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | IndexedKeys,
    varlen: VarlenMetadata | None,
    window: AttentionWindow,
    scale: float,
    *,
    eager: bool,
) -> torch.Tensor:
    """Applies an explicit sparse selection within the layer's window and packed segments.

    Returns:
        The attended values in batch, token, head, feature order.
    """
    pos = torch.arange(q.size(1), device=q.device)
    if isinstance(mask, IndexedKeys):
        if varlen is not None:
            mask = mask.within_segments(varlen.segment_ids(q.size(1)))
        if window != AttentionWindow(None, 0):
            mask = replace(mask, indices=mask.indices.masked_fill(~window.sees(pos[:, None] - mask.indices), -1))
        return mask.attend(q, k, v, scale, is_causal=window == AttentionWindow(None, 0))
    if not eager and mask.ndim == 0 and mask.dtype == torch.bool and window == AttentionWindow(None, 0):
        # Let SDPA choose a causal kernel for the projected dtype, head width and device.
        cuts = (0, q.size(1)) if varlen is None else varlen.cu_seqlens.tolist()
        blocks = [
            F.scaled_dot_product_attention(
                q[:, start:end].transpose(1, 2),
                k[:, start:end].transpose(1, 2),
                v[:, start:end].transpose(1, 2),
                is_causal=True,
                scale=scale,
                enable_gqa=q.size(2) != k.size(2),
            ).transpose(1, 2)
            for start, end in pairwise(cuts)
            if end > start
        ]
        if blocks:
            out = blocks[0] if len(blocks) == 1 else torch.cat(blocks, 1)
            return out.masked_fill(~mask, 0.0)
    allowed = window.sees(pos[:, None] - pos)
    if varlen is not None:
        segments = varlen.segment_ids(q.size(1))
        allowed &= segments[:, None] == segments
    bias = mask & allowed if mask.dtype == torch.bool else mask.float().masked_fill(~allowed, -torch.inf)
    query, key, value = (x.transpose(1, 2) for x in (q, k, v))
    if eager or (bias.dtype == torch.float32 and q.dtype in {torch.float16, torch.bfloat16}):
        with torch.autocast(q.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(
                query.float(),
                key.float(),
                value.float(),
                attn_mask=bias,
                scale=scale,
                enable_gqa=q.size(2) != k.size(2),
            )
        return out.transpose(1, 2).to(q.dtype)
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=bias,
        scale=scale,
        enable_gqa=q.size(2) != k.size(2),
    ).transpose(1, 2)
