"""Lightning index scores for one chunk of causal queries."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from .topk import topk_selector


@triton.jit
def _dot(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    if a.dtype == tl.float32:
        # Split native FP32 operands into high and low parts for tensor-core accumulation.
        ah = a.to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        if b.dtype == tl.bfloat16:
            return tl.dot(ah, bh, tl.dot(al, bh))
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        return tl.dot(ah, bh, tl.dot(al, bh) + tl.dot(ah, bl))
    else:
        return tl.dot(a, b)


@triton.jit
def _score_tile(
    Q: tl.tensor,
    K: tl.tensor,
    W: tl.tensor,
    Out: tl.tensor,
    START: tl.tensor,
    WIDTH: tl.tensor,
    SEQ: tl.constexpr,
    KEY_SEQ: tl.constexpr,
    RATIO: tl.constexpr,
    CHUNK: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BH: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    key_block = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    keys = key_block * BK + tl.arange(0, BK)
    out = Out + (batch * CHUNK + query) * WIDTH + keys
    visible = (START + query + 1) // RATIO
    if key_block * BK >= visible:
        tl.store(out, -float("inf"), keys < WIDTH)
        return
    heads = tl.arange(0, BH)
    dims = tl.arange(0, BD).to(tl.int64)
    query_row = batch * SEQ + START + query
    q = tl.load(
        Q + (query_row * HEADS + heads[:, None]) * DIM + dims[None, :],
        (heads[:, None] < HEADS) & (dims[None, :] < DIM),
        0,
    )
    k = tl.load(
        K + (batch * KEY_SEQ + keys[:, None]) * DIM + dims[None, :],
        (keys[:, None] < KEY_SEQ) & (dims[None, :] < DIM),
        0,
    )
    w = tl.load(W + query_row * HEADS + heads, heads < HEADS, 0)
    dots = _dot(q, tl.trans(k))
    scores = tl.sum(w[:, None] * tl.maximum(dots * SCALE, 0.0), 0)
    tl.store(out, tl.where(keys < visible, scores, -float("inf")), keys < WIDTH)


def causal_index_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    start: int,
    count: int,
    *,
    key_count: int | None = None,
    compression_ratio: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    """Scores a query chunk against the keys, reducing indexer heads inside each tile.

    Returns:
        Causal scores over the first ``key_count`` keys (all keys by default).

    Raises:
        ValueError: If the requested prefix extends outside the input.
    """
    batch, seq, heads, dim = q.shape
    width = k.size(1) if key_count is None else key_count
    if compression_ratio < 1 or not 0 <= width <= k.size(1):
        raise ValueError(f"Invalid compressed prefix width {width} or ratio {compression_ratio}.")
    out = q.new_empty((batch, count, width), dtype=torch.float32)
    with torch.cuda.device(q.device):
        cast(Callable[..., None], _score_tile[count, triton.cdiv(width, 64), batch])(
            q,
            k,
            weights,
            out,
            start,
            width,
            seq,
            k.size(1),
            compression_ratio,
            count,
            heads,
            dim,
            max(16, triton.next_power_of_2(heads)),
            max(16, triton.next_power_of_2(dim)),
            64,
            dim**-0.5 if scale is None else scale,
        )
    return out


@triton.jit
def _maximum_with_nan(lhs: tl.tensor, rhs: tl.tensor) -> tl.tensor:
    return tl.maximum(lhs, rhs, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _group_scores(
    Q: tl.tensor,
    K: tl.tensor,
    W: tl.tensor,
    Groups: tl.tensor,
    Out: tl.tensor,
    START: tl.tensor,
    WIDTH: tl.tensor,
    SEQ: tl.constexpr,
    ROWS: tl.constexpr,
    COUNT: tl.constexpr,
    GROUP: tl.constexpr,
    BQ: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
):
    # The Hopper BF16 indexer has eight 64-dimensional heads sharing each key.
    # Flatten the tile grid so long prefixes can exceed the CUDA grid-y limit.
    tile = tl.program_id(0).to(tl.int64)
    query_block = tile % tl.cdiv(ROWS, BQ)
    key_block = tile // tl.cdiv(ROWS, BQ)
    batch = tl.program_id(1).to(tl.int64)
    rows = query_block * BQ + tl.arange(0, BQ)
    slots = key_block * BK + tl.arange(0, BK)
    if Groups is None:
        keys = slots
        columns = key_block * (BK // GROUP) + tl.arange(0, BK // GROUP)
        width = tl.cdiv(WIDTH, GROUP)
    else:
        tl.static_assert(BQ == 1)
        group = tl.load(Groups + (batch * ROWS + query_block) * COUNT + slots // GROUP, slots < COUNT * GROUP, -1)
        keys = group.to(tl.int64) * GROUP + slots % GROUP
        columns = slots
        width = COUNT * GROUP
    out = Out + (batch * ROWS + rows[:, None]) * width + columns[None, :]
    valid = (rows[:, None] < ROWS) & (columns[None, :] < width)
    if Groups is None and key_block * BK > START + (query_block + 1) * BQ - 1:
        tl.store(out, -float("inf"), valid)
        return
    lanes = tl.arange(0, BQ * BH)
    query = query_block * BQ + lanes // BH
    head = lanes % BH
    qrow = (batch * SEQ + START + query) * 8 + head
    active = (query < ROWS) & (head < 8)
    dims = tl.arange(0, 64)
    q = tl.load(Q + qrow[:, None] * 64 + dims[None, :], active[:, None], 0)
    k = tl.load(K + (batch * SEQ + keys[:, None]) * 64 + dims[None, :], ((keys >= 0) & (keys < WIDTH))[:, None], 0)
    w = tl.load(W + qrow, active, 0)
    dots = tl.dot(q, tl.trans(k))
    weighted = (w[:, None] * tl.maximum(dots * 0.125, 0.0)).reshape(BQ, BH, BK)
    # Use the same FP32 addition order for group bounds and individual key scores.
    for level in tl.static_range(3 if BH == 8 else 4):
        left, right = tl.split(weighted.reshape(BQ, 2, BH >> (level + 1), BK).permute(0, 2, 3, 1))
        weighted = left + right
    scores = tl.where(
        (keys[None, :] >= 0) & (keys[None, :] <= START + rows[:, None]), weighted.reshape(BQ, BK), -float("inf")
    )
    if Groups is None:
        scores = tl.reduce(scores.reshape(BQ, BK // GROUP, GROUP), 2, _maximum_with_nan)
    tl.store(out, scores, valid)


def grouped_causal_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    start: int,
    rows: int,
    width: int,
    count: int,
) -> torch.Tensor:
    """Selects causal keys from contiguous BF16 projections for an indexer with eight 64-dimensional heads.

    Returns:
        Int32 indices of the top-scoring keys, with -1 for excluded positions.

    Raises:
        ValueError: If the prefix, query range or projection layout is incompatible with the scorer.
    """
    group = 8
    batch, seq = q.shape[:2]
    if not (0 <= start < start + rows <= width <= seq and 0 < count <= triton.cdiv(width, group)):
        raise ValueError("Invalid grouped routing prefix, query range or top-k.")
    if q.shape[2:] != (8, 64) or k.shape != (batch, seq, 64) or weights.shape != (batch, seq, 8):
        raise ValueError("Grouped routing requires eight indexer heads of width 64 and one shared key per token.")
    if not all(t.is_contiguous() and t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, weights)):
        raise ValueError("Expected contiguous BF16 projections on the same device.")
    select = topk_selector(q.device, seq, count, prefix_width=width)
    shape = (start, width, seq, rows, count, group)
    with torch.cuda.device(q.device):
        maxima = q.new_empty((batch, rows, triton.cdiv(width, group)), dtype=torch.float32)
        tiles = triton.cdiv(rows, 8) * triton.cdiv(width, 128)
        cast(Callable[..., None], _group_scores[tiles, batch])(
            q, k, weights, None, maxima, *shape, BQ=8, BH=8, BK=128, enable_fp_fusion=False
        )
        # Each retained group contains a distinct key at least as large as every omitted score.
        groups = select(maxima, count).sort().values
        del maxima
        scores = q.new_empty((batch, rows, count * group), dtype=torch.float32)
        tiles = rows * triton.cdiv(count * group, 64)
        cast(Callable[..., None], _group_scores[tiles, batch])(
            q, k, weights, groups, scores, *shape, BQ=1, BH=16, BK=64, enable_fp_fusion=False
        )
        slots = select(scores, count)
        selected_groups = groups.gather(-1, (slots // group).clamp_min_(0).long())
        return (selected_groups * group + slots % group).masked_fill_(slots < 0, -1)
