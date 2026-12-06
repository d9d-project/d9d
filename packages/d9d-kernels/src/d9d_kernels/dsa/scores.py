"""Lightning index scores for one chunk of causal queries."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl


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
    if key_block * BK > START + query:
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
        K + (batch * SEQ + keys[:, None]) * DIM + dims[None, :], (keys[:, None] < SEQ) & (dims[None, :] < DIM), 0
    )
    w = tl.load(W + query_row * HEADS + heads, heads < HEADS, 0)
    dots = _dot(q, tl.trans(k))
    scores = tl.sum(w[:, None] * tl.maximum(dots * SCALE, 0.0), 0)
    tl.store(out, tl.where(keys <= START + query, scores, -float("inf")), keys < WIDTH)


def causal_index_scores(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor, start: int, count: int, *, key_count: int | None = None
) -> torch.Tensor:
    """Scores a query chunk against the keys, reducing indexer heads inside each tile.

    Returns:
        Causal scores over the first ``key_count`` keys (all keys by default).

    Raises:
        ValueError: If the requested prefix extends outside the input.
    """
    batch, seq, heads, dim = q.shape
    width = seq if key_count is None else key_count
    if not 0 <= width <= seq:
        raise ValueError(f"Expected a key prefix between 0 and {seq}, got {width}.")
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
            count,
            heads,
            dim,
            max(16, triton.next_power_of_2(heads)),
            max(16, triton.next_power_of_2(dim)),
            64,
            dim**-0.5,
        )
    return out
