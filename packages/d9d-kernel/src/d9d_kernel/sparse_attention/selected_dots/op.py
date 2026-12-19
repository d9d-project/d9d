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


@triton.jit
def _load_key_slice(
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
def _selected_dots_forward_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    out_ptr: tl.tensor,
    seq_k: int,
    count: int,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_h: int,
    sk_d: int,
    si_b: int,
    si_s: int,
    si_h: int,
    si_c: int,
    so_b: int,
    so_s: int,
    so_h: int,
    so_c: int,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    D_HEAD: tl.constexpr,
    BD_HEAD: tl.constexpr,
    D_TAIL: tl.constexpr,
    BD_TAIL: tl.constexpr,
    TILE: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    tiles_per_group: tl.constexpr = (GROUP + HEADS - 1) // HEADS
    kv_head = head_tile // tiles_per_group
    local_heads = (head_tile % tiles_per_group) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    heads = kv_head * GROUP + local_heads
    head_mask = local_heads < GROUP

    d_lo = tl.arange(0, BD_HEAD).to(tl.int64)
    q_base = q_ptr + batch * sq_b + query * sq_s + heads[:, None] * sq_h
    q_lo = tl.load(q_base + d_lo[None, :] * sq_d, mask=head_mask[:, None] & (d_lo[None, :] < D_HEAD), other=0.0)
    if D_TAIL > 0:
        d_hi = tl.arange(0, BD_TAIL).to(tl.int64)
        q_hi = tl.load(
            q_base + (D_HEAD + d_hi[None, :]) * sq_d, mask=head_mask[:, None] & (d_hi[None, :] < D_TAIL), other=0.0
        )

    idx_row = idx_ptr + batch * si_b + query * si_s + kv_head * si_h
    k_batch = k_ptr + batch * sk_b
    out_base = out_ptr + batch * so_b + query * so_s + heads[:, None] * so_h

    for start in range(tl.cdiv(count, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        slot_mask = slots < count
        keys = tl.load(idx_row + slots * si_c, mask=slot_mask, other=-1).to(tl.int64)
        valid = slot_mask & (keys >= 0) & (keys < seq_k)

        k_lo = _load_key_slice(k_batch, keys, valid, kv_head, 0, D_HEAD, BD_HEAD, sk_s, sk_h, sk_d)
        scores = dot_fp32(q_lo, tl.trans(k_lo), USE_IEEE)
        if D_TAIL > 0:
            k_hi = _load_key_slice(k_batch, keys, valid, kv_head, D_HEAD, D_TAIL, BD_TAIL, sk_s, sk_h, sk_d)
            scores += dot_fp32(q_hi, tl.trans(k_hi), USE_IEEE)

        scores = tl.where(valid[None, :], scores, 0.0)
        tl.store(out_base + slots[None, :] * so_c, scores, mask=head_mask[:, None] & slot_mask[None, :])


@triton.jit
def _selected_dots_backward_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    grad_ptr: tl.tensor,
    dq_ptr: tl.tensor,
    dk_ptr: tl.tensor,
    seq_k: int,
    count: int,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_h: int,
    sk_d: int,
    si_b: int,
    si_s: int,
    si_h: int,
    si_c: int,
    sg_b: int,
    sg_s: int,
    sg_h: int,
    sg_c: int,
    sdq_b: int,
    sdq_s: int,
    sdq_h: int,
    sdq_d: int,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    D_HEAD: tl.constexpr,
    BD_HEAD: tl.constexpr,
    D_TAIL: tl.constexpr,
    BD_TAIL: tl.constexpr,
    TILE: tl.constexpr,
    USE_IEEE: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DK: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    tiles_per_group: tl.constexpr = (GROUP + HEADS - 1) // HEADS
    kv_head = head_tile // tiles_per_group
    local_heads = (head_tile % tiles_per_group) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    heads = kv_head * GROUP + local_heads
    head_mask = local_heads < GROUP

    d_lo = tl.arange(0, BD_HEAD).to(tl.int64)
    q_lo_mask = head_mask[:, None] & (d_lo[None, :] < D_HEAD)
    q_base = q_ptr + batch * sq_b + query * sq_s + heads[:, None] * sq_h
    q_lo = tl.load(q_base + d_lo[None, :] * sq_d, mask=q_lo_mask, other=0.0)
    dq_lo = tl.zeros((HEADS, BD_HEAD), dtype=tl.float32)
    if D_TAIL > 0:
        d_hi = tl.arange(0, BD_TAIL).to(tl.int64)
        q_hi_mask = head_mask[:, None] & (d_hi[None, :] < D_TAIL)
        q_hi = tl.load(q_base + (D_HEAD + d_hi[None, :]) * sq_d, mask=q_hi_mask, other=0.0)
        dq_hi = tl.zeros((HEADS, BD_TAIL), dtype=tl.float32)

    idx_row = idx_ptr + batch * si_b + query * si_s + kv_head * si_h
    k_batch = k_ptr + batch * sk_b
    grad_base = grad_ptr + batch * sg_b + query * sg_s + heads[:, None] * sg_h

    for start in range(tl.cdiv(count, TILE)):
        slots = start * TILE + tl.arange(0, TILE).to(tl.int64)
        slot_mask = slots < count
        keys = tl.load(idx_row + slots * si_c, mask=slot_mask, other=-1).to(tl.int64)
        valid = slot_mask & (keys >= 0) & (keys < seq_k)

        grad = tl.load(grad_base + slots[None, :] * sg_c, mask=head_mask[:, None] & valid[None, :], other=0.0).to(
            tl.float32
        )

        if COMPUTE_DQ:
            k_lo = _load_key_slice(k_batch, keys, valid, kv_head, 0, D_HEAD, BD_HEAD, sk_s, sk_h, sk_d)
            dq_lo += dot_fp32(grad.to(k_lo.dtype), k_lo, USE_IEEE)
            if D_TAIL > 0:
                k_hi = _load_key_slice(k_batch, keys, valid, kv_head, D_HEAD, D_TAIL, BD_TAIL, sk_s, sk_h, sk_d)
                dq_hi += dot_fp32(grad.to(k_hi.dtype), k_hi, USE_IEEE)

        if COMPUTE_DK:
            kv_rows = (batch * seq_k + keys) * KV_HEADS + kv_head
            dk_lo = dot_fp32(tl.trans(grad).to(q_lo.dtype), q_lo, USE_IEEE)
            tl.atomic_add(
                dk_ptr + kv_rows[:, None] * D + d_lo[None, :],
                dk_lo,
                mask=valid[:, None] & (d_lo[None, :] < D_HEAD),
                sem="relaxed",
            )
            if D_TAIL > 0:
                dk_hi = dot_fp32(tl.trans(grad).to(q_hi.dtype), q_hi, USE_IEEE)
                tl.atomic_add(
                    dk_ptr + kv_rows[:, None] * D + (D_HEAD + d_hi[None, :]),
                    dk_hi,
                    mask=valid[:, None] & (d_hi[None, :] < D_TAIL),
                    sem="relaxed",
                )

    if COMPUTE_DQ:
        dq_base = dq_ptr + batch * sdq_b + query * sdq_s + heads[:, None] * sdq_h
        tl.store(dq_base + d_lo[None, :] * sdq_d, dq_lo.to(dq_ptr.dtype.element_ty), mask=q_lo_mask)
        if D_TAIL > 0:
            tl.store(dq_base + (D_HEAD + d_hi[None, :]) * sdq_d, dq_hi.to(dq_ptr.dtype.element_ty), mask=q_hi_mask)


def _index_strides(indices: torch.Tensor) -> tuple[int, int, int, int]:
    if indices.ndim == 3:
        sb, ss, sc = indices.stride()
        return sb, ss, 0, sc
    sb, ss, sh, sc = indices.stride()
    return sb, ss, sh, sc


def selected_dots_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Computes per-head dot products between queries and selected keys in fp32.

    Args:
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        indices: Selected key positions. Values outside ``[0, seq_k)`` produce zeros.
            Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.

    Returns:
        Dot products in fp32. Shape: ``(batch, seq_q, heads, count)``.
    """
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    count = indices.shape[-1]

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        return torch.zeros((batch, seq_q, heads, count), device=q.device, dtype=torch.float32)

    out = torch.empty((batch, seq_q, heads, count), device=q.device, dtype=torch.float32)
    group = heads // kv_heads
    tile_heads = max(_GROUP_HEADS, min(32, triton.next_power_of_2(group)))
    d_head, bd_head, d_tail, bd_tail = split_head_dim(head_dim, max_dim=768)
    si_b, si_s, si_h, si_c = _index_strides(indices)

    grid = (seq_q, kv_heads * triton.cdiv(group, tile_heads), batch)
    with torch.cuda.device(q.device):
        _selected_dots_forward_kernel[grid](
            q,
            k,
            indices,
            out,
            seq_k,
            count,
            *q.stride(),
            *k.stride(),
            si_b,
            si_s,
            si_h,
            si_c,
            *out.stride(),
            GROUP=group,
            HEADS=tile_heads,
            D_HEAD=d_head,
            BD_HEAD=bd_head,
            D_TAIL=d_tail,
            BD_TAIL=bd_tail,
            TILE=_TILE_KEYS,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(4),
        )
    return out


def selected_dots_backward(
    grad_scores: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    indices: torch.Tensor,
    *,
    compute_grad_q: bool = True,
    compute_grad_k: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Computes gradients for per-head dot products over selected keys.

    Args:
        grad_scores: Upstream gradient in fp32 or input dtype. Shape: ``(batch, seq_q, heads, count)``.
        q: Queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Keys. Shape: ``(batch, seq_k, kv_heads, head_dim)``.
        indices: Selected key positions. Shape: ``(batch, seq_q, count)`` or ``(batch, seq_q, kv_heads, count)``.
        compute_grad_q: Whether to compute the gradient with respect to ``q``.
        compute_grad_k: Whether to compute the gradient with respect to ``k``.

    Returns:
        Tuple ``(grad_q, grad_k)``, with ``None`` for inputs whose gradient is not requested.

    Raises:
        RuntimeError: If deterministic algorithms are enabled and ``compute_grad_k`` is ``True``.
    """
    if not (compute_grad_q or compute_grad_k):
        return None, None
    if compute_grad_k:
        check_atomic_determinism("selected_dots")

    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    count = indices.shape[-1]

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        return (
            alloc_optional_zeros(compute_grad_q, tuple(q.shape), q.device, q.dtype),
            alloc_optional_zeros(compute_grad_k, tuple(k.shape), k.device, k.dtype),
        )

    dq = alloc_optional_empty(compute_grad_q, (batch, seq_q, heads, head_dim), q.device, q.dtype)
    dk_fp32 = alloc_optional_zeros(compute_grad_k, (batch, seq_k, kv_heads, head_dim), k.device, torch.float32)

    group = heads // kv_heads
    tile_heads = max(_GROUP_HEADS, min(32, triton.next_power_of_2(group)))
    d_head, bd_head, d_tail, bd_tail = split_head_dim(head_dim, max_dim=768)
    si_b, si_s, si_h, si_c = _index_strides(indices)
    dq_target = ptr_or_fallback(dq, q)

    grid = (seq_q, kv_heads * triton.cdiv(group, tile_heads), batch)
    with torch.cuda.device(q.device):
        _selected_dots_backward_kernel[grid](
            q,
            k,
            indices,
            grad_scores,
            dq_target,
            ptr_or_fallback(dk_fp32, k),
            seq_k,
            count,
            *q.stride(),
            *k.stride(),
            si_b,
            si_s,
            si_h,
            si_c,
            *grad_scores.stride(),
            *dq_target.stride(),
            KV_HEADS=kv_heads,
            GROUP=group,
            HEADS=tile_heads,
            D=head_dim,
            D_HEAD=d_head,
            BD_HEAD=bd_head,
            D_TAIL=d_tail,
            BD_TAIL=bd_tail,
            TILE=_TILE_KEYS,
            USE_IEEE=q.dtype == torch.float32,
            COMPUTE_DQ=compute_grad_q,
            COMPUTE_DK=compute_grad_k,
            **launch_options(4),
        )
    return dq, cast_optional(dk_fp32, k.dtype)
