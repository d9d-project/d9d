from collections.abc import Callable
from typing import cast

import torch
import triton
import triton.language as tl

from ..dsa.device import supports_sparse_triton


@triton.jit
def _maxima(
    Q: tl.tensor,
    K: tl.tensor,
    Out: tl.tensor,
    START: tl.tensor,
    SEQ: tl.constexpr,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
    WIDTH: tl.tensor,
    BQ: tl.constexpr,
    GROUPS: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    lane = tl.arange(0, BQ * GROUPS)
    row = tile % tl.cdiv(ROWS, BQ) * BQ + lane // GROUPS
    head = group * GROUPS + lane % GROUPS
    block = tile // tl.cdiv(ROWS, BQ)
    col = block * BLOCK + tl.arange(0, BK)
    dims = tl.arange(0, BD)
    dst = Out + ((batch * ROWS + row) * H + head) * WIDTH + block
    if block >= (START + tl.max(row, 0)) // BLOCK:
        tl.store(dst, -float("inf"), row < ROWS)
        return
    q = tl.load(
        Q + (((batch * SEQ + START + row) * H + head) * D)[:, None] + dims[None, :],
        (row < ROWS)[:, None] & (dims < D)[None, :],
        0,
    )
    k = tl.load(
        K + ((batch * SEQ + col) * D)[:, None] + dims[None, :],
        ((col < SEQ) & (tl.arange(0, BK) < BLOCK))[:, None] & (dims < D)[None, :],
        0,
    )
    dots = tl.dot(q, tl.trans(k))
    mx = tl.max(tl.where(tl.arange(0, BK)[None, :] < BLOCK, dots, -float("inf")), 1)
    tl.store(dst, tl.where(block < (START + row) // BLOCK, mx, -float("inf")), row < ROWS)


@torch.no_grad()
def select_blocks(q: torch.Tensor, k: torch.Tensor, block: int, count: int) -> torch.Tensor:
    """Selects KV blocks independently for each group, reserving one slot for the current block.

    The score of a closed block is the largest dot product of the query with the index keys of the block.

    Args:
        q: Index queries, one for each KV group. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        k: Index keys, one for each token. Shape: ``(batch, seq_len, head_dim)``.
        block: Number of tokens in one block.
        count: Number of blocks to select for each query, including the current block.

    Returns:
        Block IDs with the current block last, padded with ``-1``.
        Shape: ``(batch, seq_len, kv_heads, min(count, num_blocks))``.

    Raises:
        ValueError: If block sizes or projection shapes, devices and dtypes are incompatible.
    """
    b, s, h, d = q.shape
    if block < 1 or count < 1 or k.shape != (b, s, d) or k.device != q.device or k.dtype != q.dtype:
        raise ValueError(
            "Expected positive block and count, and one matching index key per token: k of shape "
            "(batch, seq_len, head_dim) with the dtype and device of q, got q "
            f"({tuple(q.shape)}, {q.dtype}, {q.device}), k ({tuple(k.shape)}, {k.dtype}, {k.device}), "
            f"block ({block}) and count ({count})."
        )
    n = triton.cdiv(s, block)
    count = min(n, count)
    pos = torch.arange(s, dtype=torch.int32, device=q.device)
    local = (pos // block).expand(b, h, -1).transpose(1, 2).unsqueeze(-1)
    if not count:
        return q.new_empty((b, s, h, 0), dtype=torch.int32)
    if count == 1:
        return local.contiguous()
    out = torch.empty((b, s, h, count), dtype=torch.int32, device=q.device)
    fused = supports_sparse_triton(q) and d <= 256 and block <= 256
    shared = (
        fused
        and q.dtype == torch.bfloat16
        and (h, d, block) == (2, 128, 128)
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )
    # Adjacent groups share the same index keys. Score both groups in a single matrix product.
    rows_per_tile, groups = (64, 2) if shared else (16, 1)
    budget = 1 << 26 if shared else 1 << 22
    chunk = max(1, budget // max(1, b * h * (n if fused else s)))
    if fused:
        q, k = q.contiguous(), k.contiguous()
    for start in range(0, s, chunk):
        rows = min(chunk, s - start)
        width = max(count - 1, (start + rows - 1) // block + 1)
        if fused:
            scores = q.new_empty((b, rows, h, width), dtype=torch.float32)
            with torch.cuda.device(q.device):
                cast(Callable[..., None], _maxima[triton.cdiv(rows, rows_per_tile) * width, h // groups, b])(
                    q,
                    k,
                    scores,
                    start,
                    s,
                    rows,
                    h,
                    d,
                    max(16, triton.next_power_of_2(d)),
                    block,
                    max(16, triton.next_power_of_2(block)),
                    width,
                    rows_per_tile,
                    groups,
                    num_warps=8 if shared else 4,
                )
        else:
            with torch.autocast(q.device.type, enabled=False):
                dots = torch.einsum("bqhd,bsd->bqhs", q[:, start : start + rows].float(), k[:, : width * block].float())
            scores = (
                torch.nn.functional.pad(dots, (0, width * block - dots.size(-1)), value=-torch.inf)
                .unflatten(-1, (width, block))
                .amax(-1)
            )
            scores.masked_fill_(torch.arange(width, device=q.device) >= local[:, start : start + rows], -torch.inf)
        values, ids = scores.topk(count - 1, sorted=False)
        out[:, start : start + rows, :, :-1] = ids.masked_fill(values.isneginf(), -1)
        out[:, start : start + rows, :, -1:] = local[:, start : start + rows]
    return out
