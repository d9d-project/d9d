from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..dsa.device import supports_sparse_triton
from ..dsa.topk import topk_backend, topk_selector


@triton.jit
def _score_key(score: tl.tensor) -> tl.tensor:
    # Block scores are nonnegative. PyTorch top-k ranks NaN above infinity and excludes padding.
    return tl.where(
        libdevice.isnan(score),
        2147483647,
        tl.where(score == -float("inf"), -1, tl.maximum(score, 0.0).to(tl.int32, bitcast=True)),
    )


@triton.jit
def _score_blocks(
    Q: tl.tensor,
    K: tl.tensor,
    Lo: tl.tensor,
    Hi: tl.tensor,
    Out: tl.tensor,
    N: tl.constexpr,
    M: tl.constexpr,
    WIDTH: tl.tensor,
    START: tl.tensor,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    Maxima: tl.tensor | None,
    GROUP: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    row0 = (tile % tl.cdiv(ROWS, BQ)) * BQ
    col = (tile // tl.cdiv(ROWS, BQ)) * BK + tl.arange(0, BK)
    row = row0 + tl.arange(0, BQ)
    lo = tl.load(Lo + START + row, row < ROWS, 0)
    hi = tl.load(Hi + START + row, row < ROWS, 0)
    dst = Out + (batch * ROWS + row[:, None]) * WIDTH + col[None, :]
    valid = (row[:, None] < ROWS) & (col[None, :] < WIDTH)
    if Maxima is not None:
        groups = (tile // tl.cdiv(ROWS, BQ)) * (BK // GROUP) + tl.arange(0, BK // GROUP)
        num_groups = tl.cdiv(WIDTH, GROUP)
        max_ptr = Maxima + (batch * ROWS + row[:, None]) * num_groups + groups[None, :]
        max_valid = (row[:, None] < ROWS) & (groups[None, :] < num_groups)
    if tl.max(hi, 0) <= tl.min(col, 0) or tl.min(lo, 0) > tl.max(col, 0):
        tl.store(dst, -float("inf"), valid)
        if Maxima is not None:
            tl.store(max_ptr, -1, max_valid)
        return
    lane = tl.arange(0, BQ * BH)
    qr = row0 + lane // BH
    head = lane % BH
    d = tl.arange(0, BD)
    q = tl.load(
        Q + (((batch * N + START + qr) * H + head) * D)[:, None] + d[None, :],
        ((qr < ROWS) & (head < H))[:, None] & (d[None, :] < D),
        0,
    )
    k = tl.load(K + ((batch * M + col) * D)[:, None] + d[None, :], (col[:, None] < WIDTH) & (d[None, :] < D), 0)
    dots = tl.maximum(tl.dot(q, tl.trans(k)), 0.0, propagate_nan=tl.PropagateNan.ALL)
    scores = tl.sum(tl.where((head < H)[:, None], dots, 0.0).reshape(BQ, BH, BK), 1)
    scores = tl.where((col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None]) & valid, scores, -float("inf"))
    tl.store(dst, scores, valid)
    if Maxima is not None:
        tl.store(max_ptr, tl.max(_score_key(scores).reshape(BQ, BK // GROUP, GROUP), 2), max_valid)


@triton.jit
def _select_candidates(
    Scores: tl.tensor,
    Groups: tl.tensor,
    Out: tl.tensor,
    width: tl.tensor,
    COUNT: tl.constexpr,
    GROUP: tl.constexpr,
    OUT_BATCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.sort(tl.load(Groups + row * COUNT + tl.arange(0, COUNT)).to(tl.int32), descending=False)
    cols = (groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]).reshape(COUNT * GROUP)
    scores = _score_key(tl.load(Scores + row * width + cols, cols < width, -float("inf")))
    pivot = tl.min(tl.topk(scores, COUNT), 0)
    # Match the CUDA gather order: all scores above the cutoff, then the earliest ties.
    above = scores > pivot
    equal = (scores == pivot) & (cols < width)
    first = tl.cumsum(above.to(tl.int32), 0) - 1
    last = tl.sum(above.to(tl.int32), 0) + tl.cumsum(equal.to(tl.int32), 0) - 1
    out = Out + (row // ROWS) * OUT_BATCH + (row % ROWS) * COUNT
    tl.store(out + first, cols, above)
    tl.store(out + last, tl.where(pivot < 0, -1, cols), equal & (last < COUNT))


def supports_block_scores(q: torch.Tensor) -> bool:
    """Returns whether the indexer heads fit the CUDA scorer tile.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.

    Returns:
        Whether ``block_scores`` uses the CUDA scorer for these queries.
    """
    return supports_sparse_triton(q) and q.size(2) <= 64 and q.size(-1) <= 256


def block_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    start: int,
    rows: int,
    width: int,
    *,
    maxima: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scores complete microblocks for a chunk of queries, summing rectified per-head dots in fp32.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Pooled block keys. Shape: ``(batch, num_blocks, index_head_dim)``.
        lo: The first block that each query may select. Shape: ``(seq_len,)``.
        hi: The end of the blocks that each query may select. Shape: ``(seq_len,)``.
        start: The first query row to score.
        rows: The number of query rows to score.
        width: The number of leading blocks to score.
        maxima: An optional output that the CUDA scorer fills with the largest score of each group of eight blocks.
            Shape: ``(batch, rows, ceil(width / 8))``.

    Returns:
        Block scores with ``-inf`` outside each query's causal segment. Shape: ``(batch, rows, width)``.

    Raises:
        ValueError: If the requested query or key range is outside the inputs.
    """
    b, n, h, d = q.shape
    if (
        k.ndim != 3
        or k.size(0) != b
        or k.size(2) != d
        or k.dtype != q.dtype
        or min(h, d) < 1
        or lo.shape != (n,)
        or hi.shape != (n,)
        or any(t.device != q.device for t in (k, lo, hi))
    ) or not (0 <= width <= k.size(1) and 0 <= start <= start + rows <= n):
        raise ValueError(
            "Block scores require a valid key prefix and query range. Expected k of shape "
            "(batch, num_blocks, index_head_dim) with the dtype of q, lo and hi of shape (seq_len,), all tensors on "
            "one device, 0 <= width <= num_blocks and 0 <= start <= start + rows <= seq_len, got "
            f"q ({tuple(q.shape)}, {q.dtype}), k ({tuple(k.shape)}, {k.dtype}), lo ({tuple(lo.shape)}), "
            f"hi ({tuple(hi.shape)}), start ({start}), rows ({rows}) and width ({width})."
        )
    if supports_block_scores(q):
        out = q.new_empty((b, rows, width), dtype=torch.float32)
        bh = max(2, triton.next_power_of_2(h))
        wide = (h, d) == (4, 128) and torch.cuda.get_device_capability(q.device) == (9, 0)
        bq = 16 if wide else max(1, min(8, 32 // bh))
        bk = 128 if wide else 64
        grid = (triton.cdiv(rows, bq) * triton.cdiv(width, bk), b)
        with torch.cuda.device(q.device):
            cast(Callable[..., None], _score_blocks[grid])(
                q.contiguous(),
                k.contiguous(),
                lo.contiguous(),
                hi.contiguous(),
                out,
                n,
                k.size(1),
                width,
                start,
                rows,
                h,
                d,
                bh,
                max(16, triton.next_power_of_2(d)),
                bq,
                bk,
                Maxima=maxima,
                GROUP=8,
            )
        return out
    with torch.autocast(q.device.type, enabled=False):
        dots = torch.einsum("bqhd,bkd->bqhk", q[:, start : start + rows].float(), k[:, :width].float())
        cols = torch.arange(width, device=q.device)
        return (
            dots.relu()
            .sum(2)
            .masked_fill((cols < lo[start : start + rows, None]) | (cols >= hi[start : start + rows, None]), -torch.inf)
        )


@torch.no_grad()
def select_blocks(q: torch.Tensor, k: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, count: int) -> torch.Tensor:
    """Returns the top complete blocks in each query's causal segment, padded with ``-1``.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Pooled block keys. Shape: ``(batch, num_blocks, index_head_dim)``.
        lo: The first block that each query may select. Shape: ``(seq_len,)``.
        hi: The end of the blocks that each query may select. Shape: ``(seq_len,)``.
        count: The number of blocks to select for each query.

    Returns:
        Selected block IDs. Shape: ``(batch, seq_len, min(count, num_blocks))``.
    """
    batch, seq, heads, _ = q.shape
    count = min(count, k.size(1))
    if not (batch and seq and count):
        return q.new_empty((batch, seq, count), dtype=torch.int32)
    if count == k.size(1):
        blocks = torch.arange(count, device=q.device, dtype=torch.int32)
        return blocks.expand(batch, seq, -1).masked_fill((blocks < lo[:, None]) | (blocks >= hi[:, None]), -1)
    ids = q.new_empty((batch, seq, count), dtype=torch.int32)
    fused = supports_block_scores(q)
    # Larger query batches amortize CUDA top-k launches on Hopper.
    budget = 1 << 26 if fused and torch.cuda.get_device_capability(q.device) == (9, 0) else 1 << 24
    rows = max(1, budget // (batch * k.size(1) * (1 if fused else heads)))
    choose = topk_selector(q.device, k.size(1), count)
    grouped = (
        fused
        and q.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and (heads, q.size(-1), count) == (4, 128, 512)
        and k.size(1) <= 65536
        and topk_backend() in {"auto", "torch"}
    )
    for start in range(0, seq, rows):
        end = min(start + rows, seq)
        width = max(count, end // 4)
        if grouped and width >= 16384:
            # The groups with the largest maxima contain a full top-k: each kept maximum beats any discarded score.
            maxima = ids.new_empty((batch, end - start, triton.cdiv(width, 8)))
            scores = block_scores(q, k, lo, hi, start, end - start, width, maxima=maxima)
            groups = maxima.topk(count, dim=-1, sorted=False).indices
            with torch.cuda.device(q.device):
                cast(Callable[..., None], _select_candidates[batch * (end - start),])(
                    scores, groups, ids[:, start:end], width, count, 8, ids.stride(0), end - start, num_warps=8
                )
            del scores, maxima, groups
        else:
            ids[:, start:end] = choose(block_scores(q, k, lo, hi, start, end - start, width), count)
    return ids


@triton.jit
def _expand_tokens(
    Blocks: tl.tensor,
    Starts: tl.tensor,
    Tail: tl.tensor,
    Out: tl.tensor,
    ROWS: tl.constexpr,
    COUNT: tl.constexpr,
    TOTAL: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    TS: tl.constexpr,
    TILE: tl.constexpr,
):
    batch_row = tl.program_id(0).to(tl.int64)
    row, batch = batch_row % ROWS, batch_row // ROWS
    slot = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
    block = tl.load(Blocks + batch * BS[0] + row * BS[1] + (slot // 4) * BS[2], slot < COUNT * 4, -1)
    valid = (block >= 0) & (block < TOTAL)
    first = tl.load(Starts + block.to(tl.int64) * SS, valid, 0)
    tail = tl.load(Tail + row * TS[0] + (slot - COUNT * 4) * TS[1], (slot >= COUNT * 4) & (slot < COUNT * 4 + 3), -1)
    token = tl.where(slot < COUNT * 4, tl.where(valid, first + slot % 4, -1), tail)
    tl.store(Out + (batch * ROWS + row) * (COUNT * 4 + 3) + slot, token, slot < COUNT * 4 + 3)


def expand_block_tokens(blocks: torch.Tensor, starts: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Expands routed block IDs and appends the three visible-tail slots.

    Args:
        blocks: Routed block IDs, padded with negative IDs. Shape: ``(batch, rows, count)``.
        starts: First token of each four-token block. Shape: ``(num_blocks,)``.
        tail: Tokens of the three visible-tail slots of each row. Shape: ``(rows, 3)``.

    Returns:
        Selected token indices in block order, with padding preserved. Shape: ``(batch, rows, count * 4 + 3)``.
    """
    batch, rows, count = blocks.shape
    out = blocks.new_empty((batch, rows, count * 4 + 3))
    if not (
        blocks.is_cuda
        and torch.version.hip is None
        and torch.cuda.get_device_capability(blocks.device) == (9, 0)
        and count == 512
        and batch * rows
    ):
        first = starts.index_select(0, blocks.flatten().clamp_min(0)).view_as(blocks)
        members = out[..., : count * 4].unflatten(-1, (count, 4))
        torch.add(first[..., None], torch.arange(4, device=blocks.device, dtype=out.dtype), out=members)
        members.masked_fill_(blocks[..., None] < 0, -1)
        out[..., count * 4 :] = tail
        return out
    grid = (batch * rows, triton.cdiv(count * 4 + 3, 256))
    with torch.cuda.device(blocks.device):
        cast(Callable[..., None], _expand_tokens[grid])(
            blocks,
            starts,
            tail,
            out,
            rows,
            count,
            starts.numel(),
            blocks.stride(),
            starts.stride(0),
            tail.stride(),
            256,
        )
    return out
