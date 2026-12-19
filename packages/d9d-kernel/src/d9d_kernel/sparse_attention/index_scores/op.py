import torch
import triton
import triton.language as tl

from .._common import dot_fp32, launch_options, validate_cuda_dtype

_INDEX_DTYPES = (torch.int32, torch.int64)
_MAX_HEADS = 128
_MAX_DIM = 256
_MAX_BLOCK_SIZE = 256


@triton.jit
def _lightning_index_scores_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    start: int,
    rows: int,
    width: int,
    ratio: int,
    scale: float,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_d: int,
    sw_b: int,
    sw_s: int,
    sw_h: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BQ: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    row_tiles = tl.cdiv(rows, BQ)
    row0 = (tile % row_tiles) * BQ
    key_block = tile // row_tiles

    row_idx = row0 + tl.arange(0, BQ).to(tl.int64)
    key_idx = key_block * BK + tl.arange(0, BK).to(tl.int64)
    out = out_ptr + (batch * rows + row_idx[:, None]) * width + key_idx[None, :]
    valid = (row_idx[:, None] < rows) & (key_idx[None, :] < width)

    if key_block * BK >= (start + row0 + BQ) // ratio:
        tl.store(out, -float("inf"), mask=valid)
        return

    lanes = tl.arange(0, BQ * BH).to(tl.int64)
    qr = row0 + lanes // BH
    head = lanes % BH
    dims = tl.arange(0, BD).to(tl.int64)
    active = (qr < rows) & (head < HEADS)

    q_addr = q_ptr + batch * sq_b + (start + qr[:, None]) * sq_s + head[:, None] * sq_h + dims[None, :] * sq_d
    q = tl.load(q_addr, mask=active[:, None] & (dims[None, :] < DIM), other=0.0)
    k_addr = k_ptr + batch * sk_b + key_idx[:, None] * sk_s + dims[None, :] * sk_d
    k = tl.load(k_addr, mask=(key_idx[:, None] < width) & (dims[None, :] < DIM), other=0.0)
    w = tl.load(w_ptr + batch * sw_b + (start + qr) * sw_s + head * sw_h, mask=active, other=0.0).to(tl.float32)

    dots = dot_fp32(q, tl.trans(k), USE_IEEE)
    activated = tl.maximum(dots * scale, 0.0, propagate_nan=tl.PropagateNan.ALL)
    weighted = tl.where(active[:, None], w[:, None] * activated, 0.0)
    scores = tl.sum(weighted.reshape(BQ, BH, BK), axis=1)
    causal = key_idx[None, :] < ((start + row_idx[:, None] + 1) // ratio)
    tl.store(out, tl.where(causal, scores, -float("inf")), mask=valid)


@triton.jit
def _block_relu_scores_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    lo_ptr: tl.tensor,
    hi_ptr: tl.tensor,
    out_ptr: tl.tensor,
    start: int,
    rows: int,
    width: int,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_d: int,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BQ: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    row_tiles = tl.cdiv(rows, BQ)
    row0 = (tile % row_tiles) * BQ
    key_block = tile // row_tiles

    row_idx = row0 + tl.arange(0, BQ).to(tl.int64)
    col_idx = key_block * BK + tl.arange(0, BK).to(tl.int64)
    row_mask = row_idx < rows
    valid = row_mask[:, None] & (col_idx[None, :] < width)
    out = out_ptr + (batch * rows + row_idx[:, None]) * width + col_idx[None, :]

    lo = tl.load(lo_ptr + start + row_idx, mask=row_mask, other=width).to(tl.int64)
    hi = tl.load(hi_ptr + start + row_idx, mask=row_mask, other=0).to(tl.int64)
    if key_block * BK >= tl.max(hi, axis=0) or tl.min(lo, axis=0) > tl.max(col_idx, axis=0):
        tl.store(out, -float("inf"), mask=valid)
        return

    lanes = tl.arange(0, BQ * BH).to(tl.int64)
    qr = row0 + lanes // BH
    head = lanes % BH
    dims = tl.arange(0, BD).to(tl.int64)
    active = (qr < rows) & (head < HEADS)

    q_addr = q_ptr + batch * sq_b + (start + qr[:, None]) * sq_s + head[:, None] * sq_h + dims[None, :] * sq_d
    q = tl.load(q_addr, mask=active[:, None] & (dims[None, :] < DIM), other=0.0)
    k_addr = k_ptr + batch * sk_b + col_idx[:, None] * sk_s + dims[None, :] * sk_d
    k = tl.load(k_addr, mask=(col_idx[:, None] < width) & (dims[None, :] < DIM), other=0.0)

    dots = tl.maximum(dot_fp32(q, tl.trans(k), USE_IEEE), 0.0, propagate_nan=tl.PropagateNan.ALL)
    scores = tl.sum(tl.where(active[:, None], dots, 0.0).reshape(BQ, BH, BK), axis=1)
    in_range = (col_idx[None, :] >= lo[:, None]) & (col_idx[None, :] < hi[:, None])
    tl.store(out, tl.where(in_range & valid, scores, -float("inf")), mask=valid)


@triton.jit
def _block_max_scores_kernel(
    q_ptr: tl.tensor,
    k_ptr: tl.tensor,
    out_ptr: tl.tensor,
    start: int,
    seq_k: int,
    rows: int,
    width: int,
    sq_b: int,
    sq_s: int,
    sq_h: int,
    sq_d: int,
    sk_b: int,
    sk_s: int,
    sk_d: int,
    H: tl.constexpr,
    DIM: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BK: tl.constexpr,
    BQ: tl.constexpr,
    USE_IEEE: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)

    row_tile = tile // width
    block = tile % width
    row = row_tile * BQ + tl.arange(0, BQ).to(tl.int64)
    row_mask = row < rows
    dst = out_ptr + ((batch * rows + row) * H + head) * width + block

    if block >= (start + row_tile * BQ + BQ - 1) // BLOCK_SIZE:
        tl.store(dst, -float("inf"), mask=row_mask)
        return

    dims = tl.arange(0, BD).to(tl.int64)
    slot = tl.arange(0, BK).to(tl.int64)
    col = block * BLOCK_SIZE + slot
    in_block = (slot < BLOCK_SIZE) & (col < seq_k)

    q_addr = q_ptr + batch * sq_b + (start + row[:, None]) * sq_s + head * sq_h + dims[None, :] * sq_d
    q = tl.load(q_addr, mask=row_mask[:, None] & (dims[None, :] < DIM), other=0.0)
    k_addr = k_ptr + batch * sk_b + col[:, None] * sk_s + dims[None, :] * sk_d
    k = tl.load(k_addr, mask=in_block[:, None] & (dims[None, :] < DIM), other=0.0)

    dots = dot_fp32(q, tl.trans(k), USE_IEEE)
    masked = tl.where(in_block[None, :], dots, -float("inf"))
    has_nan = tl.sum((~(masked <= float("inf"))).to(tl.int32), axis=1) > 0
    mx = tl.where(has_nan, float("nan"), tl.max(masked, axis=1))
    tl.store(dst, tl.where(block < (start + row) // BLOCK_SIZE, mx, -float("inf")), mask=row_mask)


def _resolve_slice(seq_q: int, seq_k: int, start: int, rows: int | None, width: int | None) -> tuple[int, int]:
    actual_rows = seq_q - start if rows is None else rows
    actual_width = seq_k if width is None else width
    if start < 0 or actual_rows < 0 or start + actual_rows > seq_q:
        raise ValueError(f"Query range [start={start}, start + rows={start + actual_rows}) is outside seq_q ({seq_q}).")
    if not 0 <= actual_width <= seq_k:
        raise ValueError(f"width ({actual_width}) must be in [0, {seq_k}].")
    return actual_rows, actual_width


@torch.no_grad()
def lightning_index_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
    ratio: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    """Computes causal weighted-ReLU index scores for a chunk of queries in fp32.

    For each query position ``t = start + r`` and key position ``j < width``, the score is
    ``sum_h weights[b, t, h] * relu((q[b, t, h] . k[b, j]) * scale)`` when
    ``j < (t + 1) // ratio`` and ``-inf`` otherwise.

    Args:
        q: Index queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Index keys. Shape: ``(batch, seq_k, head_dim)``.
        weights: Per-head weights. Shape: ``(batch, seq_q, heads)``.
        start: First query position in the chunk.
        rows: Number of query positions to score. Defaults to ``seq_q - start``.
        width: Number of leading keys to score. Defaults to ``seq_k``.
        ratio: Number of tokens per key (1 for token-level keys, >1 for compressed summaries).
        scale: Dot-product scale factor. Defaults to ``head_dim ** -0.5``.

    Returns:
        Causal fp32 scores with ``-inf`` outside each query's visible keys.
        Shape: ``(batch, rows, width)``.

    Raises:
        ValueError: If tensor shapes, devices, dtypes, dimensions or slice bounds are invalid.
    """
    validate_cuda_dtype(q, "q")
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        raise ValueError(
            f"Expected q 4D, k 3D and weights 3D; got q ({q.ndim}D), k ({k.ndim}D) and weights ({weights.ndim}D)."
        )
    batch, seq_q, heads, dim = q.shape
    if k.shape[0] != batch or k.shape[2] != dim or weights.shape != (batch, seq_q, heads):
        raise ValueError(
            f"Incompatible shapes: q ({tuple(q.shape)}), k ({tuple(k.shape)}) and weights ({tuple(weights.shape)})."
        )
    if {k.device, weights.device} != {q.device} or {k.dtype, weights.dtype} != {q.dtype}:
        raise ValueError("q, k and weights must share the same CUDA device and dtype.")
    if not 1 <= heads <= _MAX_HEADS or not 1 <= dim <= _MAX_DIM:
        raise ValueError(f"heads ({heads}) must be in [1, {_MAX_HEADS}] and head_dim ({dim}) in [1, {_MAX_DIM}].")
    if ratio < 1:
        raise ValueError(f"ratio ({ratio}) must be positive.")

    actual_rows, actual_width = _resolve_slice(seq_q, k.shape[1], start, rows, width)
    out = torch.empty((batch, actual_rows, actual_width), device=q.device, dtype=torch.float32)
    if batch == 0 or actual_rows == 0 or actual_width == 0:
        return out

    bh = triton.next_power_of_2(heads)
    bq = max(1, 32 // bh)
    bk = 64
    bd = max(16, triton.next_power_of_2(dim))
    actual_scale = dim**-0.5 if scale is None else scale

    grid = (triton.cdiv(actual_rows, bq) * triton.cdiv(actual_width, bk), batch)
    with torch.cuda.device(q.device):
        _lightning_index_scores_kernel[grid](
            q,
            k,
            weights,
            out,
            start,
            actual_rows,
            actual_width,
            ratio,
            actual_scale,
            *q.stride(),
            *k.stride(),
            *weights.stride(),
            HEADS=heads,
            DIM=dim,
            BQ=bq,
            BH=bh,
            BK=bk,
            BD=bd,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(4),
        )
    return out


@torch.no_grad()
def block_relu_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """Computes range-masked ReLU block index scores for a chunk of queries in fp32.

    For each query position ``t = start + r`` and block ``j < width``, the score is
    ``sum_h relu(q[b, t, h] . k[b, j])`` when ``lo[t] <= j < hi[t]`` and ``-inf`` otherwise.

    Args:
        q: Index queries. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Pooled block keys. Shape: ``(batch, num_blocks, head_dim)``.
        lo: Inclusive lower block index per query (``int32`` or ``int64``). Shape: ``(seq_q,)``.
        hi: Exclusive upper block index per query (``int32`` or ``int64``). Shape: ``(seq_q,)``.
        start: First query position in the chunk.
        rows: Number of query positions to score. Defaults to ``seq_q - start``.
        width: Number of leading blocks to score. Defaults to ``num_blocks``.

    Returns:
        Range-masked fp32 block scores. Shape: ``(batch, rows, width)``.

    Raises:
        ValueError: If tensor shapes, devices, dtypes, dimensions or slice bounds are invalid.
    """
    validate_cuda_dtype(q, "q")
    if q.ndim != 4 or k.ndim != 3:
        raise ValueError(f"Expected q 4D and k 3D; got q ({q.ndim}D) and k ({k.ndim}D).")
    batch, seq_q, heads, dim = q.shape
    if k.shape[0] != batch or k.shape[2] != dim or lo.shape != (seq_q,) or hi.shape != (seq_q,):
        raise ValueError(
            f"Incompatible shapes: q ({tuple(q.shape)}), k ({tuple(k.shape)}), "
            f"lo ({tuple(lo.shape)}) and hi ({tuple(hi.shape)})."
        )
    if {k.device, lo.device, hi.device} != {q.device} or k.dtype != q.dtype:
        raise ValueError("q, k, lo and hi must live on the same CUDA device and q and k must share a dtype.")
    if lo.dtype not in _INDEX_DTYPES or hi.dtype not in _INDEX_DTYPES:
        raise ValueError(f"lo ({lo.dtype}) and hi ({hi.dtype}) must be int32 or int64.")
    if not 1 <= heads <= _MAX_HEADS or not 1 <= dim <= _MAX_DIM:
        raise ValueError(f"heads ({heads}) must be in [1, {_MAX_HEADS}] and head_dim ({dim}) in [1, {_MAX_DIM}].")

    actual_rows, actual_width = _resolve_slice(seq_q, k.shape[1], start, rows, width)
    out = torch.empty((batch, actual_rows, actual_width), device=q.device, dtype=torch.float32)
    if batch == 0 or actual_rows == 0 or actual_width == 0:
        return out

    lo_contig = lo.contiguous()
    hi_contig = hi.contiguous()
    bh = triton.next_power_of_2(heads)
    bq = max(1, 32 // bh)
    bk = 64
    bd = max(16, triton.next_power_of_2(dim))

    grid = (triton.cdiv(actual_rows, bq) * triton.cdiv(actual_width, bk), batch)
    with torch.cuda.device(q.device):
        _block_relu_scores_kernel[grid](
            q,
            k,
            lo_contig,
            hi_contig,
            out,
            start,
            actual_rows,
            actual_width,
            *q.stride(),
            *k.stride(),
            HEADS=heads,
            DIM=dim,
            BQ=bq,
            BH=bh,
            BK=bk,
            BD=bd,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(4),
        )
    return out


@torch.no_grad()
def block_max_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    """Computes per-head closed-block maximum dot-product scores for a chunk of queries in fp32.

    For each query position ``t = start + r``, head ``h`` and block ``blk < width``, the score is
    ``max_{i in block(blk)} (q[b, t, h] . k[b, i])`` when ``blk < t // block_size`` (strictly
    closed preceding blocks) and ``-inf`` otherwise.

    Args:
        q: Index queries, one per KV head group. Shape: ``(batch, seq_q, heads, head_dim)``.
        k: Per-token index keys. Shape: ``(batch, seq_k, head_dim)``.
        block_size: Number of tokens in one block.
        start: First query position in the chunk.
        rows: Number of query positions to score. Defaults to ``seq_q - start``.
        width: Number of leading blocks to score. Defaults to ``ceil(seq_k / block_size)``.

    Returns:
        Closed-block fp32 maxima scores. Shape: ``(batch, rows, heads, width)``.

    Raises:
        ValueError: If tensor shapes, devices, dtypes, block size or slice bounds are invalid.
    """
    validate_cuda_dtype(q, "q")
    if q.ndim != 4 or k.ndim != 3:
        raise ValueError(f"Expected q 4D and k 3D; got q ({q.ndim}D) and k ({k.ndim}D).")
    batch, seq_q, heads, dim = q.shape
    seq_k = k.shape[1]
    if k.shape[0] != batch or k.shape[2] != dim:
        raise ValueError(f"Incompatible shapes: q ({tuple(q.shape)}) and k ({tuple(k.shape)}).")
    if k.device != q.device or k.dtype != q.dtype:
        raise ValueError("q and k must live on the same CUDA device and share a dtype.")
    if heads < 1 or not 1 <= dim <= _MAX_DIM or not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise ValueError(
            f"heads ({heads}) must be positive, head_dim ({dim}) in [1, {_MAX_DIM}] "
            f"and block_size ({block_size}) in [1, {_MAX_BLOCK_SIZE}]."
        )

    num_blocks = triton.cdiv(seq_k, block_size)
    actual_rows, actual_width = _resolve_slice(seq_q, num_blocks, start, rows, width)
    out = torch.empty((batch, actual_rows, heads, actual_width), device=q.device, dtype=torch.float32)
    if batch == 0 or actual_rows == 0 or actual_width == 0:
        return out

    bq = 16
    bk = max(16, triton.next_power_of_2(block_size))
    bd = max(16, triton.next_power_of_2(dim))

    grid = (triton.cdiv(actual_rows, bq) * actual_width, heads, batch)
    with torch.cuda.device(q.device):
        _block_max_scores_kernel[grid](
            q,
            k,
            out,
            start,
            seq_k,
            actual_rows,
            actual_width,
            *q.stride(),
            *k.stride(),
            H=heads,
            DIM=dim,
            BD=bd,
            BLOCK_SIZE=block_size,
            BK=bk,
            BQ=bq,
            USE_IEEE=q.dtype == torch.float32,
            **launch_options(4),
        )
    return out
