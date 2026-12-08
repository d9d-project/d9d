"""Lightning index scores for one chunk of causal queries."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .device import supports_sparse_triton
from .topk import _torch_topk, topk_selector


@triton.jit
def _dot(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    if a.dtype == tl.float32:
        # Split native fp32 operands into high and low parts for tensor-core accumulation.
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
    BQ: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    row0 = (tile % tl.cdiv(CHUNK, BQ)) * BQ
    key_block = tile // tl.cdiv(CHUNK, BQ)
    batch = tl.program_id(1).to(tl.int64)
    rows = row0 + tl.arange(0, BQ)
    keys = key_block * BK + tl.arange(0, BK)
    out = Out + (batch * CHUNK + rows[:, None]) * WIDTH + keys[None, :]
    valid = (rows[:, None] < CHUNK) & (keys[None, :] < WIDTH)
    if key_block * BK >= (START + row0 + BQ) // RATIO:
        tl.store(out, -float("inf"), valid)
        return
    lanes = tl.arange(0, BQ * BH)
    qr = row0 + lanes // BH
    head = lanes % BH
    dims = tl.arange(0, BD).to(tl.int64)
    query_row = (batch * SEQ + START + qr) * HEADS + head
    active = (qr < CHUNK) & (head < HEADS)
    q = tl.load(Q + query_row[:, None] * DIM + dims[None, :], active[:, None] & (dims[None, :] < DIM), 0)
    k = tl.load(
        K + (batch * KEY_SEQ + keys[:, None]) * DIM + dims[None, :], (keys[:, None] < WIDTH) & (dims[None, :] < DIM), 0
    )
    w = tl.load(W + query_row, active, 0)
    dots = _dot(q, tl.trans(k))
    scores = tl.sum((w[:, None] * tl.maximum(dots * SCALE, 0.0)).reshape(BQ, BH, BK), 1)
    tl.store(out, tl.where(keys[None, :] < ((START + rows[:, None] + 1) // RATIO), scores, -float("inf")), valid)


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

    The score of a key is the sum over the heads of the weighted ReLU of the scaled dot products.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Index keys. Shape: ``(batch, num_keys, head_dim)``.
        weights: Weight of each head. Shape: ``(batch, seq_len, heads)``.
        start: Position of the first query of the chunk.
        count: Number of queries in the chunk.
        key_count: Number of leading keys to score, or ``None`` for all keys.
        compression_ratio: Number of tokens in one key. A query sees the keys that are complete at its position.
        scale: Factor of the dot products, or ``None`` for ``head_dim ** -0.5``.

    Returns:
        Causal fp32 scores over the first ``key_count`` keys (all keys by default), with ``-inf`` for the keys that a
        query does not see. Shape: ``(batch, count, key_count)``.

    Raises:
        ValueError: If the requested prefix extends outside the input.
    """
    batch, seq, heads, dim = q.shape
    width = k.size(1) if key_count is None else key_count
    if compression_ratio < 1 or not 0 <= width <= k.size(1):
        raise ValueError(
            f"Expected key_count between 0 and the number of keys ({k.size(1)}) and a positive compression_ratio, "
            f"got key_count ({width}) and compression_ratio ({compression_ratio})."
        )
    out = q.new_empty((batch, count, width), dtype=torch.float32)
    # Tile several queries against each compressed key block to reuse its rows on Hopper.
    wide = compression_ratio > 1 and q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device) == (9, 0)
    bh = triton.next_power_of_2(heads) if wide else max(16, triton.next_power_of_2(heads))
    bq = max(1, 64 // bh) if wide else 1
    bk = 128 if wide else 64
    with torch.cuda.device(q.device):
        cast(Callable[..., None], _score_tile[triton.cdiv(count, bq) * triton.cdiv(width, bk), batch])(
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
            bh,
            max(16, triton.next_power_of_2(dim)),
            bk,
            dim**-0.5 if scale is None else scale,
            bq,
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
    QDesc: tl.tensor_descriptor | None,
    KDesc: tl.tensor_descriptor | None,
):
    # The Hopper bf16 indexer has eight 64-dimensional heads sharing each key.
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
    if QDesc is not None and KDesc is not None:
        q = QDesc.load([((batch * SEQ + START + query_block * BQ) * 8).to(tl.int32), 0])
        k = KDesc.load([(batch * SEQ + key_block * BK).to(tl.int32), 0])
    else:
        q = tl.load(Q + qrow[:, None] * 64 + dims[None, :], active[:, None], 0)
        k = tl.load(K + (batch * SEQ + keys[:, None]) * 64 + dims[None, :], ((keys >= 0) & (keys < WIDTH))[:, None], 0)
    w = tl.load(W + qrow, active, 0)
    dots = tl.dot(q, tl.trans(k))
    weighted = (w[:, None] * tl.maximum(dots * 0.125, 0.0)).reshape(BQ, BH, BK)
    # Use the same fp32 addition order for group bounds and individual key scores.
    for level in tl.static_range(3 if BH == 8 else 4):
        left, right = tl.split(weighted.reshape(BQ, 2, BH >> (level + 1), BK).permute(0, 2, 3, 1))
        weighted = left + right
    scores = tl.where(
        (keys[None, :] >= 0) & (keys[None, :] <= START + rows[:, None]), weighted.reshape(BQ, BK), -float("inf")
    )
    if Groups is None:
        scores = tl.reduce(scores.reshape(BQ, BK // GROUP, GROUP), 2, _maximum_with_nan)
    tl.store(out, scores, valid)


@triton.jit
def _sort_selected_groups(Values: tl.tensor, Ids: tl.tensor, Out: tl.tensor, COUNT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offset = row * COUNT + tl.arange(0, COUNT)
    values = tl.load(Values + offset)
    ids = tl.load(Ids + offset).to(tl.int32)
    groups = tl.sort(tl.where(values == -float("inf"), -1, ids), descending=False)
    tl.store(Out + offset, groups)


@triton.jit
def _selected_token_ids(
    Values: tl.tensor,
    Slots: tl.tensor,
    Groups: tl.tensor,
    Out: tl.tensor,
    ELEMENTS: tl.constexpr,
    COUNT: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Values + offset, offset < ELEMENTS, -float("inf"))
    slots = tl.load(Slots + offset, offset < ELEMENTS, 0).to(tl.int32)
    valid = values != -float("inf")
    groups = tl.load(Groups + offset // COUNT * COUNT + slots // GROUP, valid, 0)
    tl.store(Out + offset, tl.where(valid, groups * GROUP + slots % GROUP, -1), offset < ELEMENTS)


def prefers_grouped_causal_topk(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, count: int) -> bool:
    """Returns whether ``grouped_causal_topk`` selects keys faster than dense scores for these projections.

    It does on H100 for eight bf16 index heads of width 64, 2048 keys and rows of 65536 tokens or more.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Index keys.
        weights: Weight of each head.
        count: Number of keys to select for each query.

    Returns:
        Whether ``grouped_causal_topk`` is faster.
    """
    return (
        supports_sparse_triton(q)
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and q.dtype == k.dtype == weights.dtype == torch.bfloat16
        and q.shape[2:] == (8, 64)
        and count == 2048
        and q.size(1) >= 65536
    )


def grouped_causal_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    start: int,
    rows: int,
    width: int,
    count: int,
) -> torch.Tensor:
    """Selects causal keys from contiguous bf16 projections for an indexer with eight 64-dimensional heads.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, 8, 64)``.
        k: Index keys, one for each token. Shape: ``(batch, seq_len, 64)``.
        weights: Weight of each head. Shape: ``(batch, seq_len, 8)``.
        start: Position of the first query.
        rows: Number of queries.
        width: Number of leading keys to select from. It must cover the last query.
        count: Number of keys to select for each query.

    Returns:
        Int32 indices of the top-scoring keys, with ``-1`` for excluded positions. Shape: ``(batch, rows, count)``.

    Raises:
        ValueError: If the prefix, query range or projection layout is incompatible with the scorer.
    """
    group = 8
    batch, seq = q.shape[:2]
    if not (0 <= start < start + rows <= width <= seq and 0 < count <= triton.cdiv(width, group)):
        raise ValueError(
            "Expected 0 <= start < start + rows <= width <= seq_len and 0 < count <= ceil(width / 8), "
            f"got start ({start}), rows ({rows}), width ({width}), seq_len ({seq}) and count ({count})."
        )
    if q.shape[2:] != (8, 64) or k.shape != (batch, seq, 64) or weights.shape != (batch, seq, 8):
        raise ValueError(
            "Grouped routing requires eight indexer heads of width 64 and one shared key per token. Expected q of "
            "shape (batch, seq_len, 8, 64), k of shape (batch, seq_len, 64) and weights of shape (batch, seq_len, 8), "
            f"got q ({tuple(q.shape)}), k ({tuple(k.shape)}) and weights ({tuple(weights.shape)})."
        )
    if not all(t.is_contiguous() and t.device == q.device and t.dtype == torch.bfloat16 for t in (q, k, weights)):
        raise ValueError(
            "Expected contiguous bf16 projections on the same device, got q "
            f"({q.dtype}, {q.device}, contiguous={q.is_contiguous()}), k "
            f"({k.dtype}, {k.device}, contiguous={k.is_contiguous()}) and weights "
            f"({weights.dtype}, {weights.device}, contiguous={weights.is_contiguous()}). "
            "Call contiguous() on the projections first."
        )
    select = topk_selector(q.device, seq, count, prefix_width=width)
    wide = count == 2048 and width >= 16 * count and torch.cuda.get_device_capability(q.device) == (9, 0)
    scan_tile, candidate_tile = (256, 128) if wide else (128, 64)
    shape = (start, width, seq, rows, count, group)
    with torch.cuda.device(q.device):
        maxima = q.new_empty((batch, rows, triton.cdiv(width, group)), dtype=torch.float32)
        # Hopper can stage the contiguous query and key tiles in shared memory with TMA.
        tma = wide and 0 < batch * seq * 8 < 2**31 and q.data_ptr() % 16 == 0 and k.data_ptr() % 16 == 0
        scan_q = TensorDescriptor.from_tensor(q.flatten(0, 2), [64, 64]) if tma else None
        scan_k = TensorDescriptor.from_tensor(k.flatten(0, 1), [scan_tile, 64]) if tma else None
        tiles = triton.cdiv(rows, 8) * triton.cdiv(width, scan_tile)
        cast(Callable[..., None], _group_scores[tiles, batch])(
            q,
            k,
            weights,
            None,
            maxima,
            *shape,
            BQ=8,
            BH=8,
            BK=scan_tile,
            QDesc=scan_q,
            KDesc=scan_k,
            enable_fp_fusion=False,
        )
        # Each retained group contains a distinct key at least as large as every omitted score.
        torch_wide = wide and select is _torch_topk
        if torch_wide:
            # Native topk returns int64 positions. Mask and sort each row directly into its int32 group table.
            values, raw_groups = maxima.topk(count, dim=-1, sorted=False)
            groups = q.new_empty((batch, rows, count), dtype=torch.int32)
            cast(Callable[..., None], _sort_selected_groups[batch * rows,])(values, raw_groups, groups, count)
            del values, raw_groups
        else:
            groups = select(maxima, count).sort().values
        del maxima
        scores = q.new_empty((batch, rows, count * group), dtype=torch.float32)
        tiles = rows * triton.cdiv(count * group, candidate_tile)
        cast(Callable[..., None], _group_scores[tiles, batch])(
            q,
            k,
            weights,
            groups,
            scores,
            *shape,
            BQ=1,
            BH=16,
            BK=candidate_tile,
            QDesc=None,
            KDesc=None,
            enable_fp_fusion=False,
        )
        if torch_wide:
            values, slots = scores.topk(count, dim=-1, sorted=False)
            out = torch.empty_like(groups)
            cast(Callable[..., None], _selected_token_ids[triton.cdiv(out.numel(), 256),])(
                values, slots, groups, out, out.numel(), count, group, 256
            )
            return out
        slots = select(scores, count)
        selected_groups = groups.gather(-1, (slots // group).clamp_min_(0).long())
        return (selected_groups * group + slots % group).masked_fill_(slots < 0, -1)
