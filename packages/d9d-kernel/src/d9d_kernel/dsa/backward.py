"""Gradients of attention over the selected key indices."""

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
