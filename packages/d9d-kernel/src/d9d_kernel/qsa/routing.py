from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from ..dsa.device import supports_sparse_triton
from ..dsa.topk import topk_selector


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
    if tl.max(hi, 0) <= tl.min(col, 0) or tl.min(lo, 0) > tl.max(col, 0):
        tl.store(dst, -float("inf"), valid)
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
    tl.store(dst, tl.where((col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None]), scores, -float("inf")), valid)


def supports_block_scores(q: torch.Tensor) -> bool:
    """Returns whether the indexer heads fit the CUDA scorer tile."""
    return supports_sparse_triton(q) and q.size(2) <= 64 and q.size(-1) <= 256


def block_scores(
    q: torch.Tensor, k: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, start: int, rows: int, width: int
) -> torch.Tensor:
    """Scores complete microblocks for a chunk of queries, summing rectified per-head dots in fp32.

    Returns:
        Block scores with minus infinity outside each query's causal segment.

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
        raise ValueError("Block scores require a valid key prefix and query range.")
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
    """Returns the top complete blocks in each query's causal segment, padded with -1."""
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
    for start in range(0, seq, rows):
        end = min(start + rows, seq)
        width = max(count, end // 4)
        ids[:, start:end] = choose(block_scores(q, k, lo, hi, start, end - start, width), count)
    return ids
