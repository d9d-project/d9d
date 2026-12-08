"""Forward kernels for token-indexed attention."""

import triton
import triton.language as tl


@triton.jit
def _online_weights(
    logits: tl.tensor, maximum: tl.tensor, denominator: tl.tensor
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    tile_max = tl.max(logits, axis=len(logits.shape) - 1)
    new_max = tl.maximum(maximum, tile_max)
    # Zero is a safe origin for the exponential on an empty row.
    origin = tl.where(new_max == -float("inf"), 0.0, new_max)
    correction = tl.exp(maximum - origin)
    weights = tl.exp(logits - tl.expand_dims(origin, len(logits.shape) - 1))
    return new_max, denominator * correction + tl.sum(weights, axis=len(logits.shape) - 1), correction, weights


@triton.jit
def _load_rows(
    ptr: tl.tensor,
    rows: tl.tensor,
    valid: tl.tensor,
    head: tl.tensor,
    dims: tl.tensor,
    width: tl.constexpr,
    strides: tl.constexpr,
) -> tl.tensor:
    offsets = rows[:, None].to(tl.int64) * strides[1] + head * strides[2] + dims[None, :] * strides[3]
    return tl.load(ptr + offsets, valid[:, None] & (dims[None, :] < width), 0)


@triton.jit
def _group_rows(
    K: tl.tensor,
    V: tl.tensor,
    batch: tl.tensor,
    keys: tl.tensor,
    valid: tl.tensor,
    kv_head: tl.tensor,
    dims: tl.tensor,
    values: tl.tensor,
    S: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    TMA: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    if TMA:
        # One descriptor row is one (batch, key position, KV head) vector.
        rows = tl.where(valid, (batch * S + keys) * KV_HEADS + kv_head, -1).to(tl.int32)
        return K.gather(rows, 0), V.gather(rows, 0)
    else:
        return (
            _load_rows(K + batch * KS[0], keys, valid, kv_head, dims, D, KS),
            _load_rows(V + batch * VS[0], keys, valid, kv_head, values, DV, VS),
        )


@triton.jit
def _forward_row(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Idx: tl.tensor,
    Bias: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    TILE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    row = batch * S + query
    dims = tl.arange(0, BD).to(tl.int64)
    values = tl.arange(0, BV).to(tl.int64)
    q = tl.load(Q + batch * QS[0] + query * QS[1] + head * QS[2] + dims * QS[3], dims < D, 0)
    maximum = -float("inf")
    denominator = 0.0
    acc = tl.full((BV,), 0, tl.float32)
    for start in range(tl.cdiv(COUNT, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        keys = tl.load(Idx + row * COUNT + slots, slots < COUNT, -1)
        valid = (keys >= 0) & (keys < S)
        k = _load_rows(K + batch * KS[0], keys, valid, head // GROUP, dims, D, KS)
        v = _load_rows(V + batch * VS[0], keys, valid, head // GROUP, values, DV, VS)
        logits = tl.sum(q[None, :].to(tl.float32) * k.to(tl.float32), 1) * SCALE
        if Bias is not None:
            logits += tl.load(
                Bias + batch * BS[0] + head * BS[1] + query * BS[2] + keys.to(tl.int64) * BS[3], valid, 0
            ).to(tl.float32)
        maximum, denominator, correction, weights = _online_weights(
            tl.where(valid, logits, -float("inf")), maximum, denominator
        )
        acc = acc * correction + tl.sum(weights[:, None] * v.to(tl.float32), 0)
    normalizer = tl.where(denominator > 0, denominator, 1.0)
    tl.store(Out + (row * H + head) * DV + values, acc / normalizer, values < DV)
    tl.store(Lse + row * H + head, tl.where(denominator > 0, maximum + tl.log(normalizer), 0.0))


@triton.jit
def _forward_group(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Idx: tl.tensor,
    Bias: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    S: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    TMA: tl.constexpr,
    Scores: tl.tensor | None = None,
    query_start: int = 0,
):
    local_row = tl.program_id(0).to(tl.int64)
    query = local_row + query_start
    group_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    row = batch * S + query
    kv_head = group_tile // tl.cdiv(GROUP, HEADS)
    local_heads = group_tile % tl.cdiv(GROUP, HEADS) * HEADS + tl.arange(0, HEADS)
    heads = kv_head * GROUP + local_heads
    dims = tl.arange(0, BD).to(tl.int64)
    values = tl.arange(0, BV).to(tl.int64)
    q_ptr = Q + batch * QS[0] + query * QS[1] + heads[:, None] * QS[2]
    if V is None:
        # The key's content vector supplies V. Only the remaining 64 channels carry RoPE.
        rotary = 512 + tl.arange(0, 64).to(tl.int64)
        q = tl.load(q_ptr + values[None, :] * QS[3])
        q_rope = tl.load(q_ptr + rotary[None, :] * QS[3])
    else:
        q = tl.load(
            q_ptr + dims[None, :] * QS[3],
            (local_heads[:, None] < GROUP) & (dims[None, :] < D),
            0,
        )
    maximum = tl.full((HEADS,), -float("inf"), tl.float32)
    denominator = tl.full((HEADS,), 0, tl.float32)
    acc = tl.full((HEADS, BV), 0, tl.float32)
    for start in range(tl.cdiv(COUNT, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        keys = tl.load(Idx + row * COUNT + slots, slots < COUNT, -1)
        valid = (keys >= 0) & (keys < S)
        if V is None:
            v = _load_rows(K + batch * KS[0], keys, valid, kv_head, values, D, KS)
            k_rope = _load_rows(K + batch * KS[0], keys, valid, kv_head, rotary, D, KS)
            raw = tl.dot(q_rope, tl.trans(k_rope), tl.dot(q, tl.trans(v)))
        else:
            k, v = _group_rows(K, V, batch, keys, valid, kv_head, dims, values, S, H // GROUP, D, DV, KS, VS, TMA)
            raw = tl.dot(q, tl.trans(k))
        if Scores is not None:
            # The consumer sees one batch row at a time, before the attention scale and masking.
            dest = Scores + (local_row * H + heads[:, None]) * COUNT + slots[None, :]
            tl.store(dest, raw, (local_heads < GROUP)[:, None] & (slots < COUNT)[None, :])
        logits = raw * SCALE
        if Bias is not None:
            logits += tl.load(
                Bias + batch * BS[0] + heads[:, None] * BS[1] + query * BS[2] + keys[None, :].to(tl.int64) * BS[3],
                (local_heads[:, None] < GROUP) & valid[None, :],
                0,
            ).to(tl.float32)
        maximum, denominator, correction, weights = _online_weights(
            tl.where(valid[None, :], logits, -float("inf")), maximum, denominator
        )
        acc = acc * correction[:, None] + tl.dot(weights.to(v.dtype), v)
    normalizer = tl.where(denominator > 0, denominator, 1.0)
    tl.store(
        Out + (row * H + heads[:, None]) * DV + values[None, :],
        acc / normalizer[:, None],
        (local_heads[:, None] < GROUP) & (values[None, :] < DV),
    )
    tl.store(Lse + row * H + heads, tl.where(denominator > 0, maximum + tl.log(normalizer), 0.0), local_heads < GROUP)
