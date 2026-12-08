"""Gradients of attention over the selected key indices."""

from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from .forward import _group_rows, _load_rows


@triton.jit
def _query_position(S: tl.constexpr, INTERLEAVE: tl.constexpr) -> tl.tensor:
    query = tl.program_id(0).to(tl.int64)
    # Spread concurrent updates over different causal histories. Keep the final partial group in order.
    width = S // INTERLEAVE
    return tl.where(query < width * INTERLEAVE, query % INTERLEAVE * width + query // INTERLEAVE, query)


@triton.jit
def _backward_row(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Idx: tl.tensor,
    Bias: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    Grad: tl.tensor,
    Dk: tl.tensor,
    Dv: tl.tensor,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    Dq: tl.tensor,
    TILE: tl.constexpr,
    INTERLEAVE: tl.constexpr,
):
    query = _query_position(S, INTERLEAVE)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    row = batch * S + query
    kv_head = head // GROUP
    dims = tl.arange(0, BD).to(tl.int64)
    values = tl.arange(0, BV).to(tl.int64)
    q = tl.load(Q + batch * QS[0] + query * QS[1] + head * QS[2] + dims * QS[3], dims < D, 0).to(tl.float32)
    grad = tl.load(Grad + batch * GS[0] + query * GS[1] + head * GS[2] + values * GS[3], values < DV, 0).to(tl.float32)
    out = tl.load(Out + (row * H + head) * DV + values, values < DV, 0).to(tl.float32)
    delta = tl.sum(grad * out, 0)
    lse = tl.load(Lse + row * H + head)
    dq = tl.full((BD,), 0, tl.float32)
    for start in range(tl.cdiv(COUNT, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        keys = tl.load(Idx + row * COUNT + slots, slots < COUNT, -1)
        valid = (keys >= 0) & (keys < S)
        k = _load_rows(K + batch * KS[0], keys, valid, kv_head, dims, D, KS).to(tl.float32)
        v = _load_rows(V + batch * VS[0], keys, valid, kv_head, values, DV, VS).to(tl.float32)
        logits = tl.sum(q[None, :] * k, 1) * SCALE
        if Bias is not None:
            logits += tl.load(
                Bias + batch * BS[0] + head * BS[1] + query * BS[2] + keys.to(tl.int64) * BS[3], valid, 0
            ).to(tl.float32)
        p = tl.exp(tl.where(valid, logits - lse, -float("inf")))
        ds = p * (tl.sum(grad[None, :] * v, 1) - delta) * SCALE
        dq += tl.sum(ds[:, None] * k, 0)
        kv_rows = (batch * S + keys) * (H // GROUP) + kv_head
        tl.atomic_add(
            Dk + kv_rows[:, None] * D + dims[None, :],
            ds[:, None] * q[None, :],
            valid[:, None] & (dims[None, :] < D),
            sem="relaxed",
        )
        tl.atomic_add(
            Dv + kv_rows[:, None] * DV + values[None, :],
            p[:, None] * grad[None, :],
            valid[:, None] & (values[None, :] < DV),
            sem="relaxed",
        )
    tl.store(Dq + (row * H + head) * D + dims, dq, dims < D)


@triton.jit
def _backward_group(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Idx: tl.tensor,
    Bias: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    Grad: tl.tensor,
    Dk: tl.tensor,
    Dv: tl.tensor,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    Dq: tl.tensor,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    TMA: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    QUERY_START: tl.tensor,
    SPLITS: tl.constexpr,
    QUERY_CHUNK: tl.constexpr,
    HEAD_MAJOR_GRAD: tl.constexpr,
    RUN_IF: tl.tensor | None = None,
):
    should_run = True if RUN_IF is None else tl.load(RUN_IF) != 0
    if not should_run:
        return
    local_query = _query_position(S, INTERLEAVE)
    query = local_query + QUERY_START
    group_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64) // SPLITS
    row = batch * S + query
    kv_head = group_tile // tl.cdiv(GROUP, HEADS)
    local_heads = group_tile % tl.cdiv(GROUP, HEADS) * HEADS + tl.arange(0, HEADS)
    heads = kv_head * GROUP + local_heads
    dims = tl.arange(0, BD).to(tl.int64)
    values = tl.arange(0, BV).to(tl.int64)
    q_mask = (local_heads[:, None] < GROUP) & (dims[None, :] < D)
    v_mask = (local_heads[:, None] < GROUP) & (values[None, :] < DV)
    q = tl.load(Q + batch * QS[0] + query * QS[1] + heads[:, None] * QS[2] + dims[None, :] * QS[3], q_mask, 0)
    grad = tl.load(Grad + batch * GS[0] + query * GS[1] + heads[:, None] * GS[2] + values[None, :] * GS[3], v_mask, 0)
    out = tl.load(Out + (row * H + heads[:, None]) * DV + values[None, :], v_mask, 0)
    delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
    lse = tl.load(Lse + row * H + heads, local_heads < GROUP, 0)
    dq = tl.full((HEADS, BD), 0, tl.float32)
    tiles = tl.cdiv(COUNT, TILE)
    split = tl.program_id(2) % SPLITS
    for tile in range(split * tiles // SPLITS, (split + 1) * tiles // SPLITS):
        slots = tile * TILE + tl.arange(0, TILE).to(tl.int64)
        keys = tl.load(Idx + row * COUNT + slots, slots < COUNT, -1)
        valid = (keys >= 0) & (keys < S)
        k, v = _group_rows(K, V, batch, keys, valid, kv_head, dims, values, S, H // GROUP, D, DV, KS, VS, TMA)
        logits = tl.dot(q, tl.trans(k)) * SCALE
        active = (local_heads[:, None] < GROUP) & valid[None, :]
        if Bias is not None:
            logits += tl.load(
                Bias + batch * BS[0] + heads[:, None] * BS[1] + query * BS[2] + keys[None, :].to(tl.int64) * BS[3],
                active,
                0,
            ).to(tl.float32)
        p = tl.exp(tl.where(active, logits - lse[:, None], -float("inf")))
        ds = p * (tl.dot(grad, tl.trans(v)) - delta[:, None]) * SCALE
        dq = tl.dot(ds.to(k.dtype), k, dq)
        if Dk is not None:
            dk = tl.dot(tl.trans(ds).to(q.dtype), q)
            dv = tl.dot(tl.trans(p).to(grad.dtype), grad)
            if HEAD_MAJOR_GRAD:
                kv_rows = (batch * (H // GROUP) + kv_head) * S + keys
            else:
                kv_rows = (batch * S + keys) * (H // GROUP) + kv_head
            tl.atomic_add(
                Dk + kv_rows[:, None] * D + dims[None, :], dk, valid[:, None] & (dims[None, :] < D), sem="relaxed"
            )
            tl.atomic_add(
                Dv + kv_rows[:, None] * DV + values[None, :], dv, valid[:, None] & (values[None, :] < DV), sem="relaxed"
            )
    if SPLITS == 1:
        tl.store(Dq + (row * H + heads[:, None]) * D + dims[None, :], dq, q_mask)
    else:
        partial_row = batch * QUERY_CHUNK + local_query
        tl.atomic_add(Dq + (partial_row * H + heads[:, None]) * D + dims[None, :], dq, q_mask, sem="relaxed")


@triton.jit
def _backward_latent(
    Q: tl.tensor,
    K: tl.tensor,
    Idx: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    Grad: tl.tensor,
    Dq: tl.tensor,
    Dk: tl.tensor,
    S: tl.constexpr,
    COUNT: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    GS: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
    BANDS: tl.constexpr,
    Bounds: tl.tensor | None = None,
    Ds: tl.tensor | None = None,
):
    query = tl.program_id(0).to(tl.int64)
    if Bounds is None:
        batch = tl.program_id(1).to(tl.int64)
        begin, end = 0, COUNT
    else:
        # The key-range schedule runs on a single batch row.
        batch = tl.full((), 0, tl.int64)
        band = tl.program_id(1)
        offsets = Bounds + query * (BANDS + 1) + band
        begin, end = tl.load(offsets), tl.load(offsets + 1)
        if begin == end:
            return
    row = batch * S + query
    heads = tl.arange(0, 16).to(tl.int64)
    latent = tl.arange(0, 512).to(tl.int64)
    rotary = 512 + tl.arange(0, 64).to(tl.int64)
    q_ptr = Q + batch * QS[0] + query * QS[1] + heads[:, None] * QS[2]
    q = tl.load(q_ptr + latent[None, :] * QS[3])
    q_rope = tl.load(q_ptr + rotary[None, :] * QS[3])
    grad_ptr = Grad + batch * GS[0] + query * GS[1] + heads[:, None] * GS[2]
    grad = tl.load(grad_ptr + latent[None, :] * GS[3])
    out = tl.load(Out + (row * 16 + heads[:, None]) * 512 + latent[None, :])
    delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
    lse = tl.load(Lse + row * 16 + heads)
    dq = tl.full((16, 512), 0, tl.float32)
    dq_rope = tl.full((16, 64), 0, tl.float32)
    for start in range(begin, end, TILE):
        slots = start + tl.arange(0, TILE)
        keys = tl.load(Idx + row * COUNT + slots, slots < end, -1).to(tl.int64)
        valid = (keys >= 0) & (keys < S)
        key_ptr = K + batch * KS[0] + keys[:, None] * KS[1]
        k = tl.load(key_ptr + latent[None, :] * KS[3], valid[:, None], 0)
        k_rope = tl.load(key_ptr + rotary[None, :] * KS[3], valid[:, None], 0)
        logits = tl.dot(q_rope, tl.trans(k_rope), tl.dot(q, tl.trans(k))) * SCALE
        prob = tl.exp(tl.where(valid[None, :], logits - lse[:, None], -float("inf")))
        ds = (prob * (tl.dot(grad, tl.trans(k)) - delta[:, None]) * SCALE).to(q.dtype)
        if Bounds is None:
            dq = tl.dot(ds, k, dq)
            dq_rope = tl.dot(ds, k_rope, dq_rope)
        else:
            score_row = (query * 16 + heads[:, None]) * COUNT
            tl.store(Ds + score_row + slots[None, :], ds, slots[None, :] < end)
        # Values are the latent prefix of K. Reduce both paths into the same fp32 accumulator.
        dk = tl.dot(tl.trans(prob.to(grad.dtype)), grad, tl.dot(tl.trans(ds), q))
        dk_rope = tl.dot(tl.trans(ds), q_rope)
        dst = Dk + (batch * S + keys[:, None]) * 576
        tl.atomic_add(dst + latent[None, :], dk, valid[:, None], sem="relaxed")
        tl.atomic_add(dst + rotary[None, :], dk_rope, valid[:, None], sem="relaxed")
    if Bounds is None:
        dst_q = Dq + (row * 16 + heads[:, None]) * 576
        tl.store(dst_q + latent[None, :], dq)
        tl.store(dst_q + rotary[None, :], dq_rope)


@triton.jit
def _order_latent_keys(
    Idx: tl.tensor,
    Ordered: tl.tensor,
    Bounds: tl.tensor,
    S: tl.constexpr,
    COUNT: tl.constexpr,
    PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    BANDS: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    slots = tl.arange(0, triton.next_power_of_2(COUNT))
    ids = tl.load(Idx + query * COUNT + slots, slots < COUNT, S)
    keys = tl.sort(tl.where((ids >= 0) & (ids < S), ids, S).to(tl.int32))
    tl.store(Ordered + query * PAD + slots, keys, slots < PAD)
    # Padding belongs to the last range, so every score-gradient slot is initialized.
    bins: tl.constexpr = triton.next_power_of_2(BANDS)
    ends = tl.cumsum(tl.histogram(tl.minimum(keys // WIDTH, BANDS - 1), bins))
    bands = tl.arange(0, bins)
    bounds = Bounds + query * (BANDS + 1)
    tl.store(bounds, 0)
    tl.store(bounds + 1 + bands, tl.minimum(ends, PAD), bands < BANDS)


@triton.jit
def _latent_query_grad(
    K: tl.tensor,
    Idx: tl.tensor,
    Ds: tl.tensor,
    Dq: tl.tensor,
    S: tl.constexpr,
    COUNT: tl.constexpr,
    KS: tl.constexpr,
    TILE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, 16)
    latent = tl.arange(0, 512).to(tl.int64)
    rotary = 512 + tl.arange(0, 64).to(tl.int64)
    dq = tl.full((16, 512), 0, tl.float32)
    dq_rope = tl.full((16, 64), 0, tl.float32)
    for tile in range(COUNT // TILE):
        slots = tile * TILE + tl.arange(0, TILE)
        keys = tl.load(Idx + query * COUNT + slots).to(tl.int64)
        valid = keys < S
        ds = tl.load(Ds + (query * 16 + heads[:, None]) * COUNT + slots[None, :])
        key_ptr = K + keys[:, None] * KS[1]
        k = tl.load(key_ptr + latent[None, :] * KS[3], valid[:, None], 0)
        k_rope = tl.load(key_ptr + rotary[None, :] * KS[3], valid[:, None], 0)
        dq = tl.dot(ds, k, dq)
        dq_rope = tl.dot(ds, k_rope, dq_rope)
    dst = Dq + (query * 16 + heads[:, None]) * 576
    tl.store(dst + latent[None, :], dq)
    tl.store(dst + rotary[None, :], dq_rope)


_MIN_BANDED_SEQUENCE = 65536
_KEY_BAND = 8192
_QUERY_CHUNK = 2048


def latent_gradients(
    q: torch.Tensor,
    k: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    grad: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    scale: float,
    block_size: int,
) -> None:
    """Accumulates shared key/value gradients by key range on long KPool sequences.

    Args:
        q: Projected queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Shared latent keys whose leading channels are the values. Shape: ``(batch, seq_len, 1, head_dim)``.
        indices: Selected keys of each query, padded with ``-1``. Shape: ``(batch, seq_len, count)``.
        out: Attention outputs. Shape: ``(batch, seq_len, heads, value_dim)``.
        lse: Logsumexp of the scaled logits of each query and head. Shape: ``(batch, seq_len, heads)``.
        grad: Gradient of the attention outputs. Shape: ``(batch, seq_len, heads, value_dim)``.
        dq: Output buffer of the query gradient. Shape: ``(batch, seq_len, heads, head_dim)``.
        dk: fp32 buffer that accumulates the key gradient. Shape: ``(batch, seq_len, 1, head_dim)``.
        scale: Multiplier for the query-key dot product.
        block_size: Width of contiguous groups selected by the router.
    """
    batch, seq, heads, _ = q.shape
    count = indices.size(-1)
    strides = q.stride(), k.stride(), grad.stride()
    if batch != 1 or block_size != 4 or count != 2051 or not _MIN_BANDED_SEQUENCE <= seq <= 262144:
        cast(Callable[..., None], _backward_latent[seq, batch])(
            q, k, indices, out, lse, grad, dq, dk, seq, count, *strides, scale, TILE=16, BANDS=0, num_warps=8
        )
        return

    bands = triton.cdiv(seq, _KEY_BAND)
    chunk = min(_QUERY_CHUNK, seq)
    padded = triton.cdiv(count, 64) * 64
    ordered = indices.new_empty((chunk, padded), dtype=torch.int32)
    bounds = ordered.new_empty((chunk, bands + 1))
    score_grad = q.new_empty((chunk, heads, padded))
    for start in range(0, seq, chunk):
        rows = min(seq - start, chunk)
        part = slice(start, start + rows)
        cast(Callable[..., None], _order_latent_keys[rows,])(
            indices[:, part], ordered, bounds, seq, count, padded, _KEY_BAND, bands, num_warps=8
        )
        cast(Callable[..., None], _backward_latent[rows, bands])(
            q[:, part],
            k,
            ordered,
            out[:, part],
            lse[:, part],
            grad[:, part],
            dq[:, part],
            dk,
            seq,
            padded,
            *strides,
            scale,
            TILE=32,
            Bounds=bounds,
            Ds=score_grad,
            BANDS=bands,
            num_warps=4,
            num_stages=2,
        )
        cast(Callable[..., None], _latent_query_grad[rows,])(
            k, ordered, score_grad, dq[:, part], seq, padded, k.stride(), TILE=64, num_warps=4
        )
