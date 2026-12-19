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
)

_TILE_KEYS = 32
_GROUP_HEADS = 16


@triton.jit
def _online_step_2d(
    scores: tl.tensor,
    mx: tl.tensor,
    denom: tl.tensor,
    acc: tl.tensor,
    values: tl.tensor,
    use_ieee: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    new_mx = tl.maximum(mx, tl.max(scores, axis=1))
    stable = tl.where(new_mx == -float("inf"), 0.0, new_mx)
    correction = tl.exp(mx - stable)
    weights = tl.exp(scores - stable[:, None])
    new_denom = denom * correction + tl.sum(weights, axis=1)
    new_acc = acc * correction[:, None] + dot_fp32(weights.to(values.dtype), values, use_ieee)
    return new_mx, new_denom, new_acc


@triton.jit
def _compressed_forward_kernel(
    q_ptr: tl.tensor,
    local_ptr: tl.tensor,
    comp_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    sink_ptr: tl.tensor,
    out_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_len: int,
    comp_len: int,
    count: int,
    window: int,
    ratio: int,
    scale: float,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sl_b: int,
    sl_s: int,
    sl_d: int,
    sc_b: int,
    sc_s: int,
    sc_d: int,
    si_b: int,
    si_s: int,
    si_c: int,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1).to(tl.int64) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BD).to(tl.int64)
    head_mask = heads < H
    active = head_mask[:, None] & (d[None, :] < D)

    q = tl.load(q_ptr + batch * sq_b + row * sq_s + heads[:, None] * sq_h + d[None, :] * sq_d, mask=active, other=0.0)
    mx = tl.load(sink_ptr + heads, mask=head_mask, other=-float("inf")).to(tl.float32)
    denom = tl.full((HEADS,), 1.0, dtype=tl.float32)
    acc = tl.zeros((HEADS, BD), dtype=tl.float32)

    local_batch = local_ptr + batch * sl_b
    for tile in range(tl.cdiv(window, TILE)):
        slot = tile * TILE + tl.arange(0, TILE).to(tl.int64)
        token = row - window + 1 + slot
        ok = (slot < window) & (token >= 0) & (token < seq_len)
        kv = tl.load(
            local_batch + token[:, None] * sl_s + d[None, :] * sl_d,
            mask=ok[:, None] & (d[None, :] < D),
            other=0.0,
        )
        scores = tl.where(ok[None, :], dot_fp32(q, tl.trans(kv), USE_IEEE) * scale, -float("inf"))
        mx, denom, acc = _online_step_2d(scores, mx, denom, acc, kv, USE_IEEE)

    visible = tl.minimum((row + 1) // ratio, comp_len)
    stop = count if HAS_INDICES else visible
    comp_batch = comp_ptr + batch * sc_b
    idx_row = idx_ptr + batch * si_b + row * si_s
    for tile in range(tl.cdiv(stop, TILE)):
        slot = tile * TILE + tl.arange(0, TILE).to(tl.int64)
        if HAS_INDICES:
            block = tl.load(idx_row + slot * si_c, mask=slot < count, other=-1).to(tl.int64)
            ok = (slot < count) & (block >= 0) & (block < visible)
        else:
            block = slot
            ok = block < visible
        kv = tl.load(
            comp_batch + block[:, None] * sc_s + d[None, :] * sc_d,
            mask=ok[:, None] & (d[None, :] < D),
            other=0.0,
        )
        scores = tl.where(ok[None, :], dot_fp32(q, tl.trans(kv), USE_IEEE) * scale, -float("inf"))
        mx, denom, acc = _online_step_2d(scores, mx, denom, acc, kv, USE_IEEE)

    stat = (batch * seq_len + row) * H + heads
    tl.store(out_ptr + stat[:, None] * D + d[None, :], (acc / denom[:, None]).to(out_ptr.dtype.element_ty), mask=active)
    tl.store(lse_ptr + stat, mx + tl.log(denom), mask=head_mask)


@triton.jit
def _compressed_backward_step(
    q: tl.tensor,
    grad: tl.tensor,
    kv: tl.tensor,
    lse: tl.tensor,
    delta: tl.tensor,
    ok: tl.tensor,
    head_mask: tl.tensor,
    scale: float,
    use_ieee: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    logits = tl.where(head_mask[:, None] & ok[None, :], dot_fp32(q, tl.trans(kv), use_ieee) * scale, -float("inf"))
    p = tl.exp(logits - lse[:, None])
    ds = p * (dot_fp32(grad, tl.trans(kv), use_ieee) - delta[:, None]) * scale
    return p, ds


@triton.jit
def _backward_kv_tile(
    q: tl.tensor,
    grad: tl.tensor,
    kv: tl.tensor,
    lse: tl.tensor,
    delta: tl.tensor,
    ok: tl.tensor,
    head_mask: tl.tensor,
    dq: tl.tensor,
    dkv_ptr: tl.tensor,
    dst_rows: tl.tensor,
    d: tl.tensor,
    scale: float,
    D: tl.constexpr,
    USE_IEEE: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DKV: tl.constexpr,
) -> tl.tensor:
    p, ds = _compressed_backward_step(q, grad, kv, lse, delta, ok, head_mask, scale, USE_IEEE)
    if COMPUTE_DQ:
        dq += dot_fp32(ds.to(kv.dtype), kv, USE_IEEE)
    if COMPUTE_DKV:
        dkv = dot_fp32(tl.trans(p.to(grad.dtype)), grad, USE_IEEE) + dot_fp32(tl.trans(ds.to(q.dtype)), q, USE_IEEE)
        tl.atomic_add(
            dkv_ptr + dst_rows[:, None] * D + d[None, :],
            dkv,
            mask=ok[:, None] & (d[None, :] < D),
            sem="relaxed",
        )
    return dq


@triton.jit
def _compressed_backward_kernel(
    q_ptr: tl.tensor,
    local_ptr: tl.tensor,
    comp_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    sink_ptr: tl.tensor,
    out_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    grad_ptr: tl.tensor,
    dq_ptr: tl.tensor,
    dlocal_ptr: tl.tensor,
    dcomp_ptr: tl.tensor,
    dsink_ptr: tl.tensor,
    seq_len: int,
    comp_len: int,
    count: int,
    window: int,
    ratio: int,
    scale: float,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sl_b: int,
    sl_s: int,
    sl_d: int,
    sc_b: int,
    sc_s: int,
    sc_d: int,
    si_b: int,
    si_s: int,
    si_c: int,
    sg_b: int,
    sg_s: int,
    sg_h: int,
    sg_d: int,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    USE_IEEE: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DLOCAL: tl.constexpr,
    COMPUTE_DCOMP: tl.constexpr,
    COMPUTE_DSINK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1).to(tl.int64) * HEADS + tl.arange(0, HEADS).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BD).to(tl.int64)
    head_mask = heads < H
    active = head_mask[:, None] & (d[None, :] < D)
    stat = (batch * seq_len + row) * H + heads

    q = tl.load(q_ptr + batch * sq_b + row * sq_s + heads[:, None] * sq_h + d[None, :] * sq_d, mask=active, other=0.0)
    grad = tl.load(
        grad_ptr + batch * sg_b + row * sg_s + heads[:, None] * sg_h + d[None, :] * sg_d, mask=active, other=0.0
    )
    out = tl.load(out_ptr + stat[:, None] * D + d[None, :], mask=active, other=0.0)
    delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), axis=1)
    lse = tl.load(lse_ptr + stat, mask=head_mask, other=0.0)

    if COMPUTE_DSINK:
        sink = tl.load(sink_ptr + heads, mask=head_mask, other=-float("inf")).to(tl.float32)
        tl.store(dsink_ptr + stat, -delta * tl.exp(sink - lse), mask=head_mask)

    dq = tl.zeros((HEADS, BD), dtype=tl.float32)

    if COMPUTE_DQ or COMPUTE_DLOCAL:
        local_batch = local_ptr + batch * sl_b
        for tile in range(tl.cdiv(window, TILE)):
            slot = tile * TILE + tl.arange(0, TILE).to(tl.int64)
            token = row - window + 1 + slot
            ok = (slot < window) & (token >= 0) & (token < seq_len)
            kv = tl.load(
                local_batch + token[:, None] * sl_s + d[None, :] * sl_d,
                mask=ok[:, None] & (d[None, :] < D),
                other=0.0,
            )
            dq = _backward_kv_tile(
                q,
                grad,
                kv,
                lse,
                delta,
                ok,
                head_mask,
                dq,
                dlocal_ptr,
                batch * seq_len + token,
                d,
                scale,
                D,
                USE_IEEE,
                COMPUTE_DQ,
                COMPUTE_DLOCAL,
            )

    if COMPUTE_DQ or COMPUTE_DCOMP:
        visible = tl.minimum((row + 1) // ratio, comp_len)
        stop = count if HAS_INDICES else visible
        comp_batch = comp_ptr + batch * sc_b
        idx_row = idx_ptr + batch * si_b + row * si_s
        for tile in range(tl.cdiv(stop, TILE)):
            slot = tile * TILE + tl.arange(0, TILE).to(tl.int64)
            if HAS_INDICES:
                block = tl.load(idx_row + slot * si_c, mask=slot < count, other=-1).to(tl.int64)
                ok = (slot < count) & (block >= 0) & (block < visible)
            else:
                block = slot
                ok = block < visible
            kv = tl.load(
                comp_batch + block[:, None] * sc_s + d[None, :] * sc_d,
                mask=ok[:, None] & (d[None, :] < D),
                other=0.0,
            )
            dq = _backward_kv_tile(
                q,
                grad,
                kv,
                lse,
                delta,
                ok,
                head_mask,
                dq,
                dcomp_ptr,
                batch * comp_len + block,
                d,
                scale,
                D,
                USE_IEEE,
                COMPUTE_DQ,
                COMPUTE_DCOMP,
            )

    if COMPUTE_DQ:
        tl.store(dq_ptr + stat[:, None] * D + d[None, :], dq.to(dq_ptr.dtype.element_ty), mask=active)


def compressed_attention_forward(
    q: torch.Tensor,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    *,
    window: int,
    ratio: int,
    indices: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes the forward pass of shared-KV compressed attention.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        local_kv: Shared local keys/values. Shape: ``(batch, seq_len, head_dim)``.
        compressed_kv: Shared compressed summary keys/values. Shape: ``(batch, comp_len, head_dim)``.
        sink: Per-head attention sink logit. Shape: ``(heads,)``.
        window: Local sliding window size.
        ratio: Number of tokens per compressed summary.
        indices: Optional selected compressed summary indices. Shape: ``(batch, seq_len, count)``.
        scale: Attention logit scale.

    Returns:
        Tuple ``(out, lse)`` where ``out`` has shape ``(batch, seq_len, heads, head_dim)`` with the
        dtype of ``q`` and ``lse`` has shape ``(batch, seq_len, heads)`` in fp32.
    """
    batch, seq_len, heads, head_dim = q.shape
    comp_len = compressed_kv.shape[1]

    if batch == 0 or seq_len == 0:
        out = torch.zeros_like(q)
        lse = torch.zeros((batch, seq_len, heads), device=q.device, dtype=torch.float32)
        return out, lse

    out = torch.empty((batch, seq_len, heads, head_dim), device=q.device, dtype=q.dtype)
    lse = torch.empty((batch, seq_len, heads), device=q.device, dtype=torch.float32)
    sink_contig = sink.contiguous()
    bd = max(16, triton.next_power_of_2(head_dim))
    count = 0 if indices is None else indices.shape[-1]
    si_b, si_s, si_c = (0, 0, 0) if indices is None else indices.stride()
    num_warps = 8 if bd >= 256 else 4

    grid = (seq_len, triton.cdiv(heads, _GROUP_HEADS), batch)
    with torch.cuda.device(q.device):
        _compressed_forward_kernel[grid](
            q,
            local_kv,
            compressed_kv,
            indices if indices is not None else local_kv,
            sink_contig,
            out,
            lse,
            seq_len,
            comp_len,
            count,
            window,
            ratio,
            scale,
            *q.stride(),
            *local_kv.stride(),
            *compressed_kv.stride(),
            si_b,
            si_s,
            si_c,
            H=heads,
            D=head_dim,
            BD=bd,
            HEADS=_GROUP_HEADS,
            TILE=_TILE_KEYS,
            HAS_INDICES=indices is not None,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(num_warps),
        )
    return out, lse


def compressed_attention_backward(
    grad_output: torch.Tensor,
    q: torch.Tensor,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    window: int,
    ratio: int,
    indices: torch.Tensor | None,
    scale: float,
    compute_grad_q: bool = True,
    compute_grad_local: bool = True,
    compute_grad_compressed: bool = True,
    compute_grad_sink: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Computes the backward pass of shared-KV compressed attention.

    Args:
        grad_output: Upstream gradient. Shape: ``(batch, seq_len, heads, head_dim)``.
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        local_kv: Shared local keys/values. Shape: ``(batch, seq_len, head_dim)``.
        compressed_kv: Shared compressed summary keys/values. Shape: ``(batch, comp_len, head_dim)``.
        sink: Per-head attention sink logit. Shape: ``(heads,)``.
        out: Forward output tensor. Shape: ``(batch, seq_len, heads, head_dim)``.
        lse: Forward log-sum-exp tensor in fp32. Shape: ``(batch, seq_len, heads)``.
        window: Local sliding window size.
        ratio: Number of tokens per compressed summary.
        indices: Optional selected compressed summary indices. Shape: ``(batch, seq_len, count)``.
        scale: Attention logit scale.
        compute_grad_q: Whether to compute the gradient with respect to ``q``.
        compute_grad_local: Whether to compute the gradient with respect to ``local_kv``.
        compute_grad_compressed: Whether to compute the gradient with respect to ``compressed_kv``.
        compute_grad_sink: Whether to compute the gradient with respect to ``sink``.

    Returns:
        Tuple ``(grad_q, grad_local, grad_compressed, grad_sink)``.

    Raises:
        RuntimeError: If deterministic algorithms are enabled and ``compute_grad_local`` or
            ``compute_grad_compressed`` is ``True``.
    """
    if not (compute_grad_q or compute_grad_local or compute_grad_compressed or compute_grad_sink):
        return None, None, None, None
    if compute_grad_local or compute_grad_compressed:
        check_atomic_determinism("compressed_attention")

    batch, seq_len, heads, head_dim = q.shape
    comp_len = compressed_kv.shape[1]

    if batch == 0 or seq_len == 0:
        return (
            alloc_optional_zeros(compute_grad_q, tuple(q.shape), q.device, q.dtype),
            alloc_optional_zeros(compute_grad_local, tuple(local_kv.shape), local_kv.device, local_kv.dtype),
            alloc_optional_zeros(
                compute_grad_compressed,
                tuple(compressed_kv.shape),
                compressed_kv.device,
                compressed_kv.dtype,
            ),
            alloc_optional_zeros(compute_grad_sink, tuple(sink.shape), sink.device, sink.dtype),
        )

    out = out.contiguous()
    lse = lse.contiguous()
    sink_contig = sink.contiguous()

    dq = alloc_optional_empty(compute_grad_q, (batch, seq_len, heads, head_dim), q.device, q.dtype)
    dl_fp32 = alloc_optional_zeros(compute_grad_local, (batch, seq_len, head_dim), local_kv.device, torch.float32)
    dc_fp32 = alloc_optional_zeros(
        compute_grad_compressed, (batch, comp_len, head_dim), compressed_kv.device, torch.float32
    )
    ds_rows = alloc_optional_empty(compute_grad_sink, (batch, seq_len, heads), q.device, torch.float32)

    bd = max(16, triton.next_power_of_2(head_dim))
    count = 0 if indices is None else indices.shape[-1]
    si_b, si_s, si_c = (0, 0, 0) if indices is None else indices.stride()
    num_warps = 8 if bd >= 256 else 4

    grid = (seq_len, triton.cdiv(heads, _GROUP_HEADS), batch)
    with torch.cuda.device(q.device):
        _compressed_backward_kernel[grid](
            q,
            local_kv,
            compressed_kv,
            ptr_or_fallback(indices, local_kv),
            sink_contig,
            out,
            lse,
            grad_output,
            ptr_or_fallback(dq, q),
            ptr_or_fallback(dl_fp32, local_kv),
            ptr_or_fallback(dc_fp32, compressed_kv),
            ptr_or_fallback(ds_rows, lse),
            seq_len,
            comp_len,
            count,
            window,
            ratio,
            scale,
            *q.stride(),
            *local_kv.stride(),
            *compressed_kv.stride(),
            si_b,
            si_s,
            si_c,
            *grad_output.stride(),
            H=heads,
            D=head_dim,
            BD=bd,
            HEADS=_GROUP_HEADS,
            TILE=_TILE_KEYS,
            HAS_INDICES=indices is not None,
            USE_IEEE=q.dtype == torch.float32,
            COMPUTE_DQ=compute_grad_q,
            COMPUTE_DLOCAL=compute_grad_local,
            COMPUTE_DCOMP=compute_grad_compressed,
            COMPUTE_DSINK=compute_grad_sink,
            **launch_options(num_warps),
        )

    ds = None if ds_rows is None else ds_rows.sum(dim=(0, 1)).to(sink.dtype)
    return dq, cast_optional(dl_fp32, local_kv.dtype), cast_optional(dc_fp32, compressed_kv.dtype), ds
