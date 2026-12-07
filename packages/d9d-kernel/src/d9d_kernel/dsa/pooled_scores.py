"""Projected teacher logits for KPool's selected four-token pools."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from .selected_kl import _maximum


@triton.jit
def _pooled_teacher(
    Q: tl.tensor,
    K: tl.tensor,
    Pools: tl.tensor,
    Slots: tl.tensor,
    Bounds: tl.tensor,
    Starts: tl.tensor,
    Out: tl.tensor,
    COUNT: tl.constexpr,
    HEADS: tl.constexpr,
    NPOOL: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    START_STRIDE: tl.constexpr,
    SCALE: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    begin = tl.load(Bounds + tile)
    end = tl.load(Bounds + tile + 1)
    if begin < end:
        # Keep sixteen keys live while processing the queries that selected one of these four pools.
        lane = tl.arange(0, 16)
        pool = tile * 4 + lane // 4
        key = tl.load(Starts + pool.to(tl.int64) * START_STRIDE, pool < NPOOL, 0).to(tl.int64) + lane % 4
        content = tl.arange(0, 128).to(tl.int64)
        rotary = 128 + tl.arange(0, 64).to(tl.int64)
        key_ptr = K + key[:, None] * KS[1] + head * KS[2]
        k = tl.load(key_ptr + content[None, :] * KS[3], (pool < NPOOL)[:, None], 0)
        k_rope = tl.load(key_ptr + rotary[None, :] * KS[3], (pool < NPOOL)[:, None], 0)
        for start in range(begin, end, 32):
            pair = start + tl.arange(0, 32)
            slot = tl.load(Slots + pair, pair < end, 0).to(tl.int64)
            query = slot // COUNT
            local_pool = tl.load(Pools + pair, pair < end, tile * 4) - tile * 4
            query_ptr = Q + query[:, None] * QS[1] + head * QS[2]
            q = tl.load(query_ptr + content[None, :] * QS[3])
            q_rope = tl.load(query_ptr + rotary[None, :] * QS[3])
            dots = tl.dot(q_rope, tl.trans(k_rope), tl.dot(q, tl.trans(k)))
            logits = tl.gather(dots, local_pool[:, None].to(tl.int32) * 4 + tl.arange(0, 4)[None, :], 1) * SCALE
            peak = tl.reduce(logits, 1, _maximum)
            shift = tl.where(tl.abs(peak) == float("inf"), 0.0, peak)
            pooled = tl.log(tl.sum(tl.exp(logits - shift[:, None]), 1)) + shift
            tl.store(Out + (query * HEADS + head) * COUNT + slot % COUNT, pooled, pair < end)


def supports_pooled_teacher(q: torch.Tensor, k: torch.Tensor, count: int) -> bool:
    """Returns whether the long-context Hopper kernel supports these projected teacher states.

    Args:
        q: Teacher queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Teacher keys. Shape: ``(batch, seq_len, heads, head_dim)``.
        count: Number of selected pools of each query.

    Returns:
        Whether ``pooled_teacher_logits`` supports the inputs.
    """
    return (
        q.shape == k.shape
        and q.size(0) == 1
        and q.size(1) >= 16384
        and q.shape[2:] == (16, 192)
        and count == 512
        and q.dtype == k.dtype == torch.bfloat16
        and q.is_cuda
        and q.device == k.device
        and torch.version.hip is None
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )


def pooled_teacher_logits(
    q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor, starts: torch.Tensor, scale: float
) -> torch.Tensor:
    """Returns detached per-head logsumexp over each selected pool in the original slot order.

    Args:
        q: Teacher queries of one sequence. Shape: ``(1, seq_len, heads, 192)``.
        k: Teacher keys of one sequence. Shape: ``(1, seq_len, heads, 192)``.
        ids: Selected pools of each query, padded with negative IDs. Shape: ``(1, seq_len, count)``.
        starts: First token of each four-token pool. Shape: ``(num_pools,)``.
        scale: Multiplier for the query-key dot product.

    Returns:
        The fp32 logsumexp of the scaled logits over the four tokens of each selected pool, with ``-inf`` for
        padding. Shape: ``(1, seq_len, heads, count)``.
    """
    count = ids.size(-1)
    pools, slots = ids.reshape(-1).sort()
    tiles = triton.cdiv(starts.numel(), 4)
    edges = (torch.arange(tiles + 1, device=ids.device, dtype=ids.dtype) * 4).clamp_max_(starts.numel())
    bounds = torch.searchsorted(pools, edges, out_int32=True)
    out = q.new_full((*q.shape[:3], count), -torch.inf, dtype=torch.float32)
    with torch.cuda.device(q.device):
        cast(Callable[..., None], _pooled_teacher[tiles, q.size(2)])(
            q,
            k,
            pools,
            slots,
            bounds,
            starts,
            out,
            count,
            q.size(2),
            starts.numel(),
            q.stride(),
            k.stride(),
            starts.stride(0),
            scale,
            num_warps=2,
        )
    return out
