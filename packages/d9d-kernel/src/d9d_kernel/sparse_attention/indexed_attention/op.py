import torch
import triton
import triton.language as tl

from .._common import (
    alloc_optional_empty,
    alloc_optional_zeros,
    cast_optional,
    check_atomic_determinism,
    dot_fp32,
    launch_options,
    ptr_or_fallback,
    split_head_dim,
)

_TILE_KEYS = 32
_GROUP_HEADS = 16
_BWD_INTERLEAVE = 16


@triton.jit
def _load_kv_slice(
    ptr: tl.tensor,
    keys: tl.tensor,
    valid: tl.tensor,
    kv_head: tl.tensor,
    d_offset: tl.constexpr,
    d_size: tl.constexpr,
    bd: tl.constexpr,
    s_seq: int,
    s_head: int,
    s_dim: int,
) -> tl.tensor:
    dims = tl.arange(0, bd).to(tl.int64)
    offsets = keys[:, None] * s_seq + kv_head * s_head + (d_offset + dims[None, :]) * s_dim
    return tl.load(ptr + offsets, mask=valid[:, None] & (dims[None, :] < d_size), other=0.0)


@triton.jit
def _online_softmax_step(
    logits: tl.tensor,
    maximum: tl.tensor,
    denominator: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    tile_max = tl.max(logits, axis=1)
    new_max = tl.maximum(maximum, tile_max)
    origin = tl.where(new_max == -float("inf"), 0.0, new_max)
    correction = tl.exp(maximum - origin)
    weights = tl.exp(logits - origin[:, None])
    new_denom = denominator * correction + tl.sum(weights, axis=1)
    return new_max, new_denom, correction, weights


@triton.jit
def _indexed_forward_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    v_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    out_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_q: int,
    seq_k: int,
    count: int,
    scale: float,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_h: int,
    sk_d: int,
    sv_b: int,
    sv_s: int,
    sv_h: int,
    sv_d: int,
    si_b: int,
    si_s: int,
    si_h: int,
    si_c: int,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    D_HEAD: tl.constexpr,
    BD_HEAD: tl.constexpr,
    D_TAIL: tl.constexpr,
    BD_TAIL: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    TILE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    group_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    tiles_per_group: tl.constexpr = (GROUP + HEADS - 1) // HEADS
    kv_head = group_tile // tiles_per_group
    local_heads = (group_tile % tiles_per_group) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    heads = kv_head * GROUP + local_heads
    head_mask = local_heads < GROUP

    d_lo = tl.arange(0, BD_HEAD).to(tl.int64)
    v_idx = tl.arange(0, BV).to(tl.int64)
    q_base = q_ptr + batch * sq_b + query * sq_s + heads[:, None] * sq_h
    q_lo = tl.load(q_base + d_lo[None, :] * sq_d, mask=head_mask[:, None] & (d_lo[None, :] < D_HEAD), other=0.0)
    if D_TAIL > 0:
        d_hi = tl.arange(0, BD_TAIL).to(tl.int64)
        q_hi = tl.load(
            q_base + (D_HEAD + d_hi[None, :]) * sq_d, mask=head_mask[:, None] & (d_hi[None, :] < D_TAIL), other=0.0
        )

    maximum = tl.full((HEADS,), -float("inf"), dtype=tl.float32)
    denominator = tl.zeros((HEADS,), dtype=tl.float32)
    acc = tl.zeros((HEADS, BV), dtype=tl.float32)
    idx_row = idx_ptr + batch * si_b + query * si_s + kv_head * si_h
    k_batch = k_ptr + batch * sk_b
    v_batch = v_ptr + batch * sv_b

    for start in range(tl.cdiv(count, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        slot_mask = slots < count
        keys = tl.load(idx_row + slots * si_c, mask=slot_mask, other=-1).to(tl.int64)
        valid = slot_mask & (keys >= 0) & (keys < seq_k)

        k_lo = _load_kv_slice(k_batch, keys, valid, kv_head, 0, D_HEAD, BD_HEAD, sk_s, sk_h, sk_d)
        raw = dot_fp32(q_lo, tl.trans(k_lo), USE_IEEE)
        if D_TAIL > 0:
            k_hi = _load_kv_slice(k_batch, keys, valid, kv_head, D_HEAD, D_TAIL, BD_TAIL, sk_s, sk_h, sk_d)
            raw += dot_fp32(q_hi, tl.trans(k_hi), USE_IEEE)

        logits = tl.where(valid[None, :], raw * scale, -float("inf"))
        maximum, denominator, correction, weights = _online_softmax_step(logits, maximum, denominator)
        v = _load_kv_slice(v_batch, keys, valid, kv_head, 0, DV, BV, sv_s, sv_h, sv_d)
        acc = acc * correction[:, None] + dot_fp32(weights.to(v.dtype), v, USE_IEEE)

    row = batch * seq_q + query
    normalizer = tl.where(denominator > 0.0, denominator, 1.0)
    out_fp32 = acc / normalizer[:, None]
    out = out_fp32.to(out_ptr.dtype.element_ty)
    offsets = (row * H + heads[:, None]) * DV + v_idx[None, :]
    mask = head_mask[:, None] & (v_idx[None, :] < DV)
    tl.store(out_ptr + offsets, out, mask=mask)
    if HAS_RESIDUAL:
        # A dominant key makes dP and delta nearly equal, so rounding delta can dominate their difference.
        tl.store(residual_ptr + offsets, out_fp32 - out.to(tl.float32), mask=mask)
    tl.store(
        lse_ptr + row * H + heads,
        tl.where(denominator > 0.0, maximum + tl.log(normalizer), 0.0),
        mask=head_mask,
    )


@triton.jit
def _interleaved_query_id(seq_q: int, interleave: tl.constexpr) -> tl.tensor:
    pid = tl.program_id(0).to(tl.int64)
    width = seq_q // interleave
    return tl.where(pid < width * interleave, (pid % interleave) * width + pid // interleave, pid)


@triton.jit
def _scatter_kv(
    dk_ptr: tl.tensor,
    dv_ptr: tl.tensor,
    kv_rows: tl.tensor,
    valid: tl.tensor,
    ds: tl.tensor,
    p: tl.tensor,
    q_lo: tl.tensor,
    q_hi: tl.tensor,
    grad: tl.tensor,
    d_lo: tl.tensor,
    d_hi: tl.tensor,
    v_idx: tl.tensor,
    D: tl.constexpr,
    D_HEAD: tl.constexpr,
    D_TAIL: tl.constexpr,
    DV: tl.constexpr,
    USE_IEEE: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
):
    if COMPUTE_DK:
        dk_lo = dot_fp32(tl.trans(ds).to(q_lo.dtype), q_lo, USE_IEEE)
        tl.atomic_add(
            dk_ptr + kv_rows[:, None] * D + d_lo[None, :],
            dk_lo,
            mask=valid[:, None] & (d_lo[None, :] < D_HEAD),
            sem="relaxed",
        )
        if D_TAIL > 0:
            dk_hi = dot_fp32(tl.trans(ds).to(q_hi.dtype), q_hi, USE_IEEE)
            tl.atomic_add(
                dk_ptr + kv_rows[:, None] * D + (D_HEAD + d_hi[None, :]),
                dk_hi,
                mask=valid[:, None] & (d_hi[None, :] < D_TAIL),
                sem="relaxed",
            )
    if COMPUTE_DV:
        dv = dot_fp32(tl.trans(p).to(grad.dtype), grad, USE_IEEE)
        tl.atomic_add(
            dv_ptr + kv_rows[:, None] * DV + v_idx[None, :],
            dv,
            mask=valid[:, None] & (v_idx[None, :] < DV),
            sem="relaxed",
        )


@triton.jit
def _indexed_backward_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    v_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    out_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    grad_ptr: tl.tensor,
    dq_ptr: tl.tensor,
    dk_ptr: tl.tensor,
    dv_ptr: tl.tensor,
    seq_q: int,
    seq_k: int,
    count: int,
    scale: float,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_h: int,
    sk_d: int,
    sv_b: int,
    sv_s: int,
    sv_h: int,
    sv_d: int,
    si_b: int,
    si_s: int,
    si_h: int,
    si_c: int,
    sg_b: int,
    sg_s: int,
    sg_h: int,
    sg_d: int,
    H: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    D_HEAD: tl.constexpr,
    BD_HEAD: tl.constexpr,
    D_TAIL: tl.constexpr,
    BD_TAIL: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    TILE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    USE_IEEE: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
    COMPUTE_DV: tl.constexpr,
):
    query = _interleaved_query_id(seq_q, INTERLEAVE)
    group_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    tiles_per_group: tl.constexpr = (GROUP + HEADS - 1) // HEADS
    kv_head = group_tile // tiles_per_group
    local_heads = (group_tile % tiles_per_group) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    heads = kv_head * GROUP + local_heads
    head_mask = local_heads < GROUP
    row = batch * seq_q + query

    d_lo = tl.arange(0, BD_HEAD).to(tl.int64)
    d_hi = tl.arange(0, BD_TAIL).to(tl.int64)
    v_idx = tl.arange(0, BV).to(tl.int64)
    q_lo_mask = head_mask[:, None] & (d_lo[None, :] < D_HEAD)
    q_hi_mask = head_mask[:, None] & (d_hi[None, :] < D_TAIL)
    v_mask = head_mask[:, None] & (v_idx[None, :] < DV)

    q_base = q_ptr + batch * sq_b + query * sq_s + heads[:, None] * sq_h
    q_lo = tl.load(q_base + d_lo[None, :] * sq_d, mask=q_lo_mask, other=0.0)
    dq_lo = tl.zeros((HEADS, BD_HEAD), dtype=tl.float32)
    q_hi = tl.zeros((HEADS, BD_TAIL), dtype=q_lo.dtype)
    dq_hi = tl.zeros((HEADS, BD_TAIL), dtype=tl.float32)
    if D_TAIL > 0:
        q_hi = tl.load(q_base + (D_HEAD + d_hi[None, :]) * sq_d, mask=q_hi_mask, other=0.0)

    grad = tl.load(grad_ptr + batch * sg_b + query * sg_s + heads[:, None] * sg_h + v_idx[None, :] * sg_d, v_mask, 0.0)
    offsets = (row * H + heads[:, None]) * DV + v_idx[None, :]
    out = tl.load(out_ptr + offsets, mask=v_mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        out += tl.load(residual_ptr + offsets, mask=v_mask, other=0.0).to(tl.float32)
    delta = tl.sum(grad.to(tl.float32) * out, axis=1)
    lse = tl.load(lse_ptr + row * H + heads, mask=head_mask, other=0.0)

    idx_row = idx_ptr + batch * si_b + query * si_s + kv_head * si_h
    k_batch = k_ptr + batch * sk_b
    v_batch = v_ptr + batch * sv_b

    for start in range(tl.cdiv(count, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        slot_mask = slots < count
        keys = tl.load(idx_row + slots * si_c, mask=slot_mask, other=-1).to(tl.int64)
        valid = slot_mask & (keys >= 0) & (keys < seq_k)

        k_lo = _load_kv_slice(k_batch, keys, valid, kv_head, 0, D_HEAD, BD_HEAD, sk_s, sk_h, sk_d)
        raw = dot_fp32(q_lo, tl.trans(k_lo), USE_IEEE)
        if D_TAIL > 0:
            k_hi = _load_kv_slice(k_batch, keys, valid, kv_head, D_HEAD, D_TAIL, BD_TAIL, sk_s, sk_h, sk_d)
            raw += dot_fp32(q_hi, tl.trans(k_hi), USE_IEEE)

        active = head_mask[:, None] & valid[None, :]
        p = tl.exp(tl.where(active, raw * scale - lse[:, None], -float("inf")))
        v = _load_kv_slice(v_batch, keys, valid, kv_head, 0, DV, BV, sv_s, sv_h, sv_d)
        ds = p * (dot_fp32(grad, tl.trans(v), USE_IEEE) - delta[:, None]) * scale

        if COMPUTE_DQ:
            dq_lo += dot_fp32(ds.to(k_lo.dtype), k_lo, USE_IEEE)
            if D_TAIL > 0:
                dq_hi += dot_fp32(ds.to(k_hi.dtype), k_hi, USE_IEEE)

        kv_rows = (batch * seq_k + keys) * KV_HEADS + kv_head
        _scatter_kv(
            dk_ptr,
            dv_ptr,
            kv_rows,
            valid,
            ds,
            p,
            q_lo,
            q_hi,
            grad,
            d_lo,
            d_hi,
            v_idx,
            D,
            D_HEAD,
            D_TAIL,
            DV,
            USE_IEEE,
            COMPUTE_DK,
            COMPUTE_DV,
        )

    if COMPUTE_DQ:
        dq_base = dq_ptr + (row * H + heads[:, None]) * D
        tl.store(dq_base + d_lo[None, :], dq_lo.to(dq_ptr.dtype.element_ty), mask=q_lo_mask)
        if D_TAIL > 0:
            tl.store(dq_base + (D_HEAD + d_hi[None, :]), dq_hi.to(dq_ptr.dtype.element_ty), mask=q_hi_mask)


def _index_strides(indices: torch.Tensor) -> tuple[int, int, int, int]:
    if indices.ndim == 3:
        sb, ss, sc = indices.stride()
        return sb, ss, 0, sc
    sb, ss, sh, sc = indices.stride()
    return sb, ss, sh, sc


def indexed_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    save_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Computes the forward pass of token-indexed sparse attention.

    Args:
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        v: Values. Shape: ``(batch, seq_k, kv_heads, v_head_dim)``.
        indices: Selected key positions per query. Values outside ``[0, seq_k)`` are masked out.
            Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.
        scale: Attention logit scale.
        save_residual: Whether to save the output rounding residual for backward.

    Returns:
        Tuple ``(out, lse, residual)``. ``out`` has the dtype of ``q`` and shape ``(batch, seq_q, heads, v_head_dim)``.
        ``lse`` has shape ``(batch, seq_q, heads)`` in fp32. The residual has the shape and dtype of ``out``.
        It is ``None`` if disabled or the forward pass skips the kernel.
    """
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    v_head_dim = v.shape[-1]
    count = indices.shape[-1]

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        out = torch.zeros((batch, seq_q, heads, v_head_dim), device=q.device, dtype=q.dtype)
        lse = torch.zeros((batch, seq_q, heads), device=q.device, dtype=torch.float32)
        return out, lse, None

    out = torch.empty((batch, seq_q, heads, v_head_dim), device=q.device, dtype=q.dtype)
    residual = torch.empty_like(out) if save_residual else None
    lse = torch.empty((batch, seq_q, heads), device=q.device, dtype=torch.float32)

    group = heads // kv_heads
    d_head, bd_head, d_tail, bd_tail = split_head_dim(head_dim, max_dim=768)
    bv = max(16, triton.next_power_of_2(v_head_dim))
    si_b, si_s, si_h, si_c = _index_strides(indices)

    head_tiles = kv_heads * triton.cdiv(group, _GROUP_HEADS)
    num_warps = 8 if max(bd_head, bv) >= 256 else 4
    grid = (seq_q, head_tiles, batch)
    with torch.cuda.device(q.device):
        _indexed_forward_kernel[grid](
            q,
            k,
            v,
            indices,
            out,
            ptr_or_fallback(residual, out),
            lse,
            seq_q,
            seq_k,
            count,
            scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            si_b,
            si_s,
            si_h,
            si_c,
            H=heads,
            GROUP=group,
            HEADS=_GROUP_HEADS,
            D_HEAD=d_head,
            BD_HEAD=bd_head,
            D_TAIL=d_tail,
            BD_TAIL=bd_tail,
            DV=v_head_dim,
            BV=bv,
            TILE=_TILE_KEYS,
            HAS_RESIDUAL=residual is not None,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(num_warps),
        )
    return out, lse, residual


def indexed_attention_backward(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    *,
    residual: torch.Tensor | None,
    compute_grad_q: bool = True,
    compute_grad_k: bool = True,
    compute_grad_v: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Computes the backward pass of token-indexed sparse attention.

    Args:
        grad_output: Upstream gradient. Shape: ``(batch, seq_q, heads, v_head_dim)``.
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        v: Values. Shape: ``(batch, seq_k, kv_heads, v_head_dim)``.
        indices: Selected key positions. Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.
        out: Forward output tensor. Shape: ``(batch, seq_q, heads, v_head_dim)``.
        lse: Forward log-sum-exp tensor in fp32. Shape: ``(batch, seq_q, heads)``.
        scale: Attention logit scale.
        residual: Output rounding residual from ``indexed_attention_forward()``, or ``None``.
        compute_grad_q: Whether to compute the gradient with respect to ``q``.
        compute_grad_k: Whether to compute the gradient with respect to ``k``.
        compute_grad_v: Whether to compute the gradient with respect to ``v``.

    Returns:
        Tuple ``(grad_q, grad_k, grad_v)``, with ``None`` for inputs whose gradient is not requested.

    Raises:
        RuntimeError: If deterministic algorithms are enabled and ``compute_grad_k`` or ``compute_grad_v`` is ``True``.
    """
    if not (compute_grad_q or compute_grad_k or compute_grad_v):
        return None, None, None
    if compute_grad_k or compute_grad_v:
        check_atomic_determinism("indexed_attention")

    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    v_head_dim = v.shape[-1]
    count = indices.shape[-1]

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        return (
            alloc_optional_zeros(compute_grad_q, tuple(q.shape), q.device, q.dtype),
            alloc_optional_zeros(compute_grad_k, tuple(k.shape), k.device, k.dtype),
            alloc_optional_zeros(compute_grad_v, tuple(v.shape), v.device, v.dtype),
        )

    out = out.contiguous()
    lse = lse.contiguous()
    dq = alloc_optional_empty(compute_grad_q, (batch, seq_q, heads, head_dim), q.device, q.dtype)
    dk_fp32 = alloc_optional_zeros(compute_grad_k, (batch, seq_k, kv_heads, head_dim), k.device, torch.float32)
    dv_fp32 = alloc_optional_zeros(compute_grad_v, (batch, seq_k, kv_heads, v_head_dim), v.device, torch.float32)

    group = heads // kv_heads
    d_head, bd_head, d_tail, bd_tail = split_head_dim(head_dim, max_dim=768)
    bv = max(16, triton.next_power_of_2(v_head_dim))
    si_b, si_s, si_h, si_c = _index_strides(indices)
    dq_arg = ptr_or_fallback(dq, q)
    dk_arg = ptr_or_fallback(dk_fp32, k)
    dv_arg = ptr_or_fallback(dv_fp32, v)

    head_tiles = kv_heads * triton.cdiv(group, _GROUP_HEADS)
    num_warps = 8 if max(bd_head, bv) >= 256 else 4
    grid = (seq_q, head_tiles, batch)
    with torch.cuda.device(q.device):
        _indexed_backward_kernel[grid](
            q,
            k,
            v,
            indices,
            out,
            ptr_or_fallback(residual, out),
            lse,
            grad_output,
            dq_arg,
            dk_arg,
            dv_arg,
            seq_q,
            seq_k,
            count,
            scale,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            si_b,
            si_s,
            si_h,
            si_c,
            *grad_output.stride(),
            H=heads,
            KV_HEADS=kv_heads,
            GROUP=group,
            HEADS=_GROUP_HEADS,
            D=head_dim,
            D_HEAD=d_head,
            BD_HEAD=bd_head,
            D_TAIL=d_tail,
            BD_TAIL=bd_tail,
            DV=v_head_dim,
            BV=bv,
            TILE=_TILE_KEYS,
            HAS_RESIDUAL=residual is not None,
            INTERLEAVE=_BWD_INTERLEAVE,
            USE_IEEE=q.dtype == torch.float32,
            COMPUTE_DQ=compute_grad_q,
            COMPUTE_DK=compute_grad_k,
            COMPUTE_DV=compute_grad_v,
            **launch_options(num_warps),
        )

    return dq, cast_optional(dk_fp32, k.dtype), cast_optional(dv_fp32, v.dtype)
