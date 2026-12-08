from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.qsa.routing import expand_block_tokens, select_blocks
from torch.nn.attention import SDPBackend, sdpa_kernel

from .sdpa import AttentionWindow
from .types import VarlenMetadata


@contextmanager
def detached_projections(device: torch.device) -> Generator[None, None, None]:
    """Runs routing or teacher projections outside autograd.

    Yields:
        The scope in which to compute the projections.
    """
    # Autocast may reuse a cast made under no_grad for a later differentiable projection.
    with (
        torch.no_grad(),
        torch.autocast(
            device.type,
            dtype=torch.get_autocast_dtype(device.type),
            enabled=torch.is_autocast_enabled(device.type),
            cache_enabled=False,
        ),
    ):
        yield


class _FloatOutputBmm(torch.autograd.Function):
    """The CUDA bmm with low-precision operands and an fp32 result."""

    @staticmethod
    def forward(ctx: Any, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return torch.bmm(left, right.to(left.dtype), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (grad,) = grad_outputs
        left, right = ctx.saved_tensors
        with torch.autocast(grad.device.type, enabled=False):
            dleft = torch.bmm(grad, right.transpose(1, 2).float())
            dright = torch.bmm(left.transpose(1, 2).float(), grad)
        return dleft.to(left.dtype), dright.to(right.dtype)


def query_key_dots(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Computes fp32 dot products between rows of equally batched query and key matrices.

    Returns:
        Scores with shape ``(..., query_rows, key_rows)``.
    """
    left = queries.reshape(-1, *queries.shape[-2:])
    right = keys.reshape(-1, *keys.shape[-2:]).transpose(1, 2)
    if queries.is_cuda and torch.version.hip is None and queries.dtype in {torch.float16, torch.bfloat16}:
        dots = _FloatOutputBmm.apply(left, right)
    else:
        dots = torch.bmm(left.float(), right.float())
    return dots.reshape(*queries.shape[:-1], keys.size(-2))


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
        The attended values. Shape: ``(batch, seq_len, num_heads, head_dim)``.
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


@dataclass(frozen=True)
class Microblocks:
    """The complete four-token blocks and the token positions in the final incomplete block of each query.

    Attributes:
        starts: The first token of each complete block, in ``torch.int32``. Shape: ``(seq_len // 4,)``.
        lo: The first complete block that each query can select. Shape: ``(seq_len,)``.
        hi: The end of the range of complete blocks that each query can select, exclusive. Shape: ``(seq_len,)``.
        tail: The tokens of the incomplete block of each query up to the query itself, padded with ``-1``.
            Shape: ``(seq_len, 3)``.
    """

    starts: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    tail: torch.Tensor

    @classmethod
    def build(cls, seq: int, device: torch.device, varlen: VarlenMetadata | None) -> "Microblocks":
        pos = torch.arange(seq, device=device, dtype=torch.int32)
        blocks = pos[: seq // 4]
        if varlen is None:
            starts = blocks * 4
            base = torch.zeros_like(pos)
            local = pos
            lo = base
        else:
            cu = varlen.cu_seqlens
            offsets = torch.nn.functional.pad((cu.diff() // 4).cumsum(0, dtype=torch.int32), (1, 0))
            seg = varlen.segment_ids(seq)
            owner = torch.bucketize(blocks, offsets[1:], right=True).clamp_max(cu.numel() - 2)
            # Unused capacity at the end is unreachable for every query.
            starts = (cu[owner] + 4 * (blocks - offsets[owner])).clamp(0, max(0, seq - 4))
            base = cu[seg]
            local = pos - base
            lo = offsets[seg]
        closed = (local + 1) // 4
        tail = (base + closed * 4)[:, None] + pos.new_tensor([0, 1, 2])
        return cls(starts, lo, lo + closed, tail.masked_fill(tail > pos[:, None], -1))

    def tokens(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        """Returns the token indices of selected blocks and the visible tail."""
        return expand_block_tokens(ids, self.starts, self.tail[start : start + ids.size(1)])

    def select(self, q: torch.Tensor, k: torch.Tensor, count: int) -> torch.Tensor:
        """Returns the highest-scoring complete blocks for each query."""
        return select_blocks(q, k, self.lo, self.hi, count)
