"""Backward reduction over selected keys grouped into contiguous tiles."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .backward import _backward_group


@triton.jit
def _merge_masks(
    left_mask: tl.tensor, left_start: tl.tensor, right_mask: tl.tensor, right_start: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    return tl.where(right_start, right_mask, left_mask | right_mask), left_start | right_start


@triton.jit
def _index_runs(
    Ids: tl.tensor,
    Cursor: tl.tensor,
    Neighbors: tl.tensor | None,
    Ordered: tl.tensor | None,
    S: tl.constexpr,
    COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    SORTED: tl.constexpr,
):
    pid = tl.program_id(0)
    query = pid // tl.cdiv(COUNT, TILE)
    lane = tl.arange(0, TILE)
    slot = pid % tl.cdiv(COUNT, TILE) * TILE + lane
    offset = query.to(tl.int64) * COUNT + slot
    ids = tl.load(Ids + offset, slot < COUNT, -1)
    ids = tl.where((ids >= 0) & (ids < S), ids, -1).to(tl.int32)
    if Ordered is not None:
        ids = tl.sort(tl.where(ids < 0, 0x7FFFFFFF, ids), descending=False)
        ids = tl.where(ids < S, ids, -1)
        tl.store(Ordered + offset, ids, slot < COUNT)
    key_lane = ids & (WIDTH - 1)
    tiles = ids // WIDTH
    following = tl.gather(ids, tl.minimum(lane + 1, TILE - 1), 0)
    if SORTED:
        boundary = (following <= ids) | (following // WIDTH != tiles)
    else:
        boundary = (following != ids + 1) | (key_lane == WIDTH - 1)
    last = (ids >= 0) & ((lane == TILE - 1) | boundary)
    dest = tl.atomic_add(Cursor + tiles, 1, last, sem="relaxed")
    if Neighbors is not None:
        begins = (lane == 0) | tl.gather(boundary, tl.maximum(lane - 1, 0), 0)
        bits, _ = tl.associative_scan((1 << key_lane, begins), 0, _merge_masks)
        length = libdevice.popc(bits.to(tl.int32))
        if SORTED:
            # The rank of a set bit recovers its slot even when a sorted run has gaps.
            entry = (query.to(tl.int64) << 32) | ((slot + 1 - length).to(tl.int64) << 16) | bits
        else:
            # A contiguous run uses 14 bits for the local row, 12 for its end slot and 3 for each end lane.
            first_lane = key_lane + 1 - length
            entry = (query.to(tl.uint32) << 18) | (slot << 6) | (first_lane << 3) | key_lane
        tl.store(Neighbors + dest, entry, last)


@triton.jit
def _row_deltas(
    Q: tl.tensor,
    Out: tl.tensor,
    Grad: tl.tensor,
    Delta: tl.tensor,
    Nonfinite: tl.tensor,
    QS: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    DV: tl.constexpr,
    GS: tl.constexpr,
    BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * 16 + tl.arange(0, 16)
    d = tl.arange(0, BV).to(tl.int64)
    mask = (row[:, None] < S * H) & (d[None, :] < DV)
    out = tl.load(Out + row[:, None] * DV + d[None, :], mask, 0).to(tl.float32)
    grad = tl.load(Grad + (row // H)[:, None] * GS[1] + (row % H)[:, None] * GS[2] + d[None, :] * GS[3], mask, 0)
    tl.store(Delta + row, tl.sum(out * grad.to(tl.float32), 1), row < S * H)
    q = tl.load(Q + (row // H)[:, None] * QS[1] + (row % H)[:, None] * QS[2] + d[None, :] * QS[3], mask, 0)
    nonfinite = (~(tl.abs(q.to(tl.float32)) < float("inf"))) | (~(tl.abs(grad.to(tl.float32)) < float("inf")))
    if tl.max(tl.max(nonfinite.to(tl.int32), 1), 0):
        tl.atomic_or(Nonfinite, 1, sem="relaxed")


@triton.jit
def _key_tile_backward(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Grad: tl.tensor,
    Delta: tl.tensor,
    Lse: tl.tensor,
    Nonfinite: tl.tensor,
    Dk: tl.tensor,
    Dv: tl.tensor,
    Start: tl.tensor,
    End: tl.tensor,
    Neighbors: tl.tensor,
    first_query: tl.tensor,
    kv_head: tl.tensor,
    ScoreGrad: tl.tensor,
    COUNT: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    SCALE: tl.constexpr,
    ROWS: tl.constexpr,
    HEAD_MAJOR_GRAD: tl.constexpr,
    WIDTH: tl.constexpr,
    SORTED: tl.constexpr,
):
    kv_head = tl.cast(kv_head, tl.int64)
    if tl.load(Nonfinite):
        return
    tile = tl.program_id(0).to(tl.int64)
    start = tl.load(Start + tile)
    end = tl.load(End + tile)
    if start == end:
        return
    within_tile = tl.arange(0, WIDTH)
    keys = tile * WIDTH + within_tile
    dims = tl.arange(0, D).to(tl.int64)
    values = tl.arange(0, DV).to(tl.int64)
    k = tl.load(K + keys[:, None] * KS[1] + kv_head * KS[2] + dims[None, :] * KS[3], keys[:, None] < S, 0)
    v = tl.load(V + keys[:, None] * VS[1] + kv_head * VS[2] + values[None, :] * VS[3], keys[:, None] < S, 0)
    dk = tl.full((WIDTH, D), 0, tl.float32)
    dv = tl.full((WIDTH, DV), 0, tl.float32)
    lanes = tl.arange(0, ROWS * GROUP)
    heads = kv_head * GROUP + lanes % GROUP
    for offset in range(0, end - start, ROWS):
        edge = start + offset + lanes // GROUP
        valid = edge < end
        entry = tl.load(Neighbors + edge, valid, 0)
        if SORTED:
            local_query = (entry >> 32).to(tl.int32)
            membership = entry.to(tl.int32)[:, None] >> within_tile[None, :]
            mask = valid[:, None] & ((membership & 1) != 0)
            first_slot = (entry.to(tl.uint32) >> 16).to(tl.int32)
            preceding = entry[:, None].to(tl.int32) & ((1 << within_tile[None, :]) - 1)
            slot = first_slot[:, None] + libdevice.popc(preceding)
        else:
            local_query = (entry.to(tl.uint32) >> 18).to(tl.int32)
            first_lane, last_lane = (entry >> 3) & 7, entry & 7
            mask = (
                valid[:, None]
                & (within_tile[None, :] >= first_lane[:, None])
                & (within_tile[None, :] <= last_lane[:, None])
            )
            end_slot = (entry >> 6) & 4095
            slot = (end_slot - last_lane)[:, None] + within_tile[None, :]
        query = first_query.to(tl.int64) + local_query
        q = tl.load(Q + query[:, None] * QS[1] + heads[:, None] * QS[2] + dims[None, :] * QS[3], valid[:, None], 0)
        do = tl.load(
            Grad + query[:, None] * GS[1] + heads[:, None] * GS[2] + values[None, :] * GS[3], valid[:, None], 0
        )
        lse = tl.load(Lse + query * H + heads, valid, 0)
        delta = tl.load(Delta + query * H + heads, valid, 0)
        p = tl.exp(tl.where(mask, tl.dot(q, tl.trans(k)) * SCALE - lse[:, None], -float("inf")))
        ds = tl.where(mask, p * (tl.dot(do, tl.trans(v)) - delta[:, None]) * SCALE, 0)
        ds = ds.to(q.dtype)
        score_offset = (local_query[:, None] * COUNT + slot) * GROUP + (lanes % GROUP)[:, None]
        tl.store(ScoreGrad + score_offset, ds, mask)
        dk = tl.dot(tl.trans(ds), q, dk)
        dv = tl.dot(tl.trans(p).to(do.dtype), do, dv)
    kv_rows = kv_head * S + keys if HEAD_MAJOR_GRAD else keys * (H // GROUP) + kv_head
    # Chunks execute in stream order. Within a chunk one CTA owns each output row.
    prev_k = tl.load(Dk + kv_rows[:, None] * D + dims[None, :], keys[:, None] < S, 0)
    prev_v = tl.load(Dv + kv_rows[:, None] * DV + values[None, :], keys[:, None] < S, 0)
    tl.store(Dk + kv_rows[:, None] * D + dims[None, :], prev_k + dk, keys[:, None] < S)
    tl.store(Dv + kv_rows[:, None] * DV + values[None, :], prev_v + dv, keys[:, None] < S)


@triton.jit
def _query_backward(
    K: tl.tensor,
    Ids: tl.tensor,
    Dq: tl.tensor,
    ScoreGrad: tl.tensor,
    Nonfinite: tl.tensor,
    first_query: tl.tensor,
    kv_head: tl.tensor,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    KS: tl.constexpr,
    TILE: tl.constexpr,
):
    kv_head = tl.cast(kv_head, tl.int64)
    if tl.load(Nonfinite):
        return
    local_query = tl.program_id(0)
    query = first_query.to(tl.int64) + local_query
    local_heads = tl.arange(0, 8)
    dims = tl.arange(0, D).to(tl.int64)
    dq = tl.full((8, D), 0, tl.float32)
    for tile in range(tl.cdiv(COUNT, TILE)):
        slots = tile * TILE + tl.arange(0, TILE)
        keys = tl.load(Ids + local_query.to(tl.int64) * COUNT + slots, slots < COUNT, -1).to(tl.int64)
        valid = (keys >= 0) & (keys < S)
        offset = (local_query * COUNT + slots[None, :]) * GROUP + local_heads[:, None]
        ds = tl.load(ScoreGrad + offset, (local_heads < GROUP)[:, None] & valid[None, :], 0)
        k = tl.load(K + keys[:, None] * KS[1] + kv_head * KS[2] + dims[None, :] * KS[3], valid[:, None], 0)
        dq = tl.dot(ds, k, dq)
    heads = kv_head * GROUP + local_heads
    tl.store(Dq + (query * H + heads[:, None]) * D + dims[None, :], dq, (local_heads < GROUP)[:, None])


_QUERY_CHUNK = 16384


def key_tile_gradients(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    scale: float,
    *,
    sort_indices: bool = False,
) -> None:
    """Computes tiled K/V gradients and reuses their score derivatives for Q.

    Args:
        q: Projected queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Projected keys. Shape: ``(batch, num_keys, kv_heads, head_dim)``.
        v: Projected values. Shape: ``(batch, num_keys, kv_heads, value_dim)``.
        ids: Selected keys of each query, padded with ``-1``. Shape: ``(batch, seq_len, count)``.
        out: Attention outputs. Shape: ``(batch, seq_len, heads, value_dim)``.
        lse: Logsumexp of the scaled logits of each query and head. Shape: ``(batch, seq_len, heads)``.
        grad: Gradient of the attention outputs. Shape: ``(batch, seq_len, heads, value_dim)``.
        dq: Output buffer of the query gradient. Shape: ``(batch, seq_len, heads, head_dim)``.
        dk: fp32 buffer that accumulates the key gradient. Shape: ``(batch, num_keys, kv_heads, head_dim)``.
        dv: fp32 buffer that accumulates the value gradient. Shape: ``(batch, num_keys, kv_heads, value_dim)``.
        scale: Multiplier for the query-key dot product.
        sort_indices: Whether to sort the selected keys of each query before the key-tile pass.
    """
    _, seq, heads, dim = q.shape
    count, value_dim = ids.size(-1), v.size(-1)
    chunk = min(seq, _QUERY_CHUNK)
    score_grad = q.new_empty((chunk, count, heads // k.size(2)))
    width, rows_per_tile, warps = (16, 16, 4) if sort_indices else (8, 4, 1)
    key_seq = k.size(1)
    num_tiles = triton.cdiv(key_seq, width)
    head_major = dk.stride(1) == dim
    delta = torch.empty_like(lse)
    nonfinite = torch.zeros((), device=q.device, dtype=torch.int32)
    cast(Callable[..., None], _row_deltas[triton.cdiv(seq * heads, 16),])(
        q, out, grad, delta, nonfinite, q.stride(), seq, heads, value_dim, grad.stride(), value_dim
    )
    gqa_args = (
        key_seq,
        heads,
        heads // k.size(2),
        count,
        dim,
        value_dim,
        q.stride(),
        k.stride(),
        v.stride(),
        grad.stride(),
        (),
        scale,
        dim,
        value_dim,
    )
    grid = (seq, k.size(2), 1)
    # Use row-wise KV updates when nonfinite operands would contaminate unselected keys in a tile.
    cast(Callable[..., None], _backward_group[grid])(
        q,
        k,
        v,
        ids,
        None,
        out,
        lse,
        grad,
        dk,
        dv,
        *gqa_args,
        dq,
        TILE=64,
        HEADS=16,
        TMA=False,
        INTERLEAVE=1,
        SPLITS=1,
        QUERY_START=0,
        QUERY_CHUNK=seq,
        HEAD_MAJOR_GRAD=head_major,
        RUN_IF=nonfinite,
        num_warps=4,
    )
    neighbors = ids.new_empty((chunk, count), dtype=torch.int64 if sort_indices else torch.int32)
    degree = ids.new_empty(num_tiles, dtype=torch.int32)
    ordered = ids.new_empty((chunk, count), dtype=torch.int32) if sort_indices else None
    for begin in range(0, seq, chunk):
        rows = min(seq - begin, chunk)
        local_ids = ids[:, begin : begin + rows]
        degree.zero_()
        tile = triton.next_power_of_2(count) if sort_indices else 256
        grid = (rows * triton.cdiv(count, tile),)
        args = key_seq, count, width, tile, sort_indices
        cast(Callable[..., None], _index_runs[grid])(local_ids, degree, None, ordered, *args, num_warps=4)
        end = degree.cumsum(0, dtype=torch.int32)
        start = end - degree
        selected = local_ids if ordered is None else ordered
        cast(Callable[..., None], _index_runs[grid])(selected, start.clone(), neighbors, None, *args, num_warps=4)
        # Reuse the score derivatives for one KV head at a time.
        for kv_head in range(k.size(2)):
            cast(Callable[..., None], _key_tile_backward[num_tiles,])(
                q,
                k,
                v,
                grad,
                delta,
                lse,
                nonfinite,
                dk,
                dv,
                start,
                end,
                neighbors,
                begin,
                kv_head,
                score_grad,
                count,
                key_seq,
                heads,
                heads // k.size(2),
                dim,
                value_dim,
                q.stride(),
                k.stride(),
                v.stride(),
                grad.stride(),
                scale,
                rows_per_tile,
                HEAD_MAJOR_GRAD=head_major,
                WIDTH=width,
                SORTED=sort_indices,
                num_warps=warps,
            )
            cast(Callable[..., None], _query_backward[rows,])(
                k,
                selected,
                dq,
                score_grad,
                nonfinite,
                begin,
                kv_head,
                key_seq,
                heads,
                heads // k.size(2),
                count,
                dim,
                k.stride(),
                TILE=16,
                num_warps=1,
            )
