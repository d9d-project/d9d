"""Dot products over selected tokens for the auxiliary indexer objective."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

from .device import supports_sparse_triton
from .forward import _load_rows
from .scores import _dot


@triton.jit
def _selected_dots_kernel(
    Q: tl.tensor,
    K: tl.tensor,
    Idx: tl.tensor,
    Scores: tl.tensor,
    Dq: tl.tensor,
    Dk: tl.tensor,
    Gates: tl.tensor,
    Dgates: tl.tensor,
    Upstream: tl.tensor,
    WS: tl.constexpr,
    DQS: tl.constexpr,
    DWS: tl.constexpr,
    SEQ: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    COUNT: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    IS: tl.constexpr,
    SS: tl.constexpr,
    BD: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    BACKWARD: tl.constexpr,
    SCALE: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    head_tile = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    kv_head = head_tile // tl.cdiv(GROUP, HEADS)
    local = head_tile % tl.cdiv(GROUP, HEADS) * HEADS + tl.arange(0, HEADS)
    heads = kv_head * GROUP + local
    dims = tl.arange(0, BD).to(tl.int64)
    head_mask = local < GROUP
    q_mask = head_mask[:, None] & (dims[None, :] < D)
    q = tl.load(Q + batch * QS[0] + query * QS[1] + heads[:, None] * QS[2] + dims[None, :] * QS[3], q_mask, 0)
    dq = tl.full((HEADS, BD), 0.0, tl.float32)
    if Gates is not None:
        gate = tl.load(Gates + batch * WS[0] + query * WS[1] + heads * WS[2], head_mask, 0).to(tl.float32)
        dgate = tl.full((HEADS,), 0, tl.float32)
        upstream = tl.load(Upstream)
    for tile in range(tl.cdiv(COUNT, TILE)):
        slots = tile * TILE + tl.arange(0, TILE).to(tl.int64)
        keys = tl.load(Idx + batch * IS[0] + query * IS[1] + slots * IS[2], slots < COUNT, -1)
        valid = (keys >= 0) & (keys < SEQ)
        k = _load_rows(K + batch * KS[0], keys, valid, kv_head, dims, D, KS).to(q.dtype)
        addr = Scores + batch * SS[0] + query * SS[1] + heads[:, None] * SS[2] + slots[None, :] * SS[3]
        if BACKWARD:
            if Gates is None:
                grad = tl.load(addr, head_mask[:, None] & valid[None, :], 0)
            else:
                ds = tl.load(Scores + batch * SS[0] + query * SS[1] + slots * SS[3], valid, 0) * upstream
                scaled = tl.where(valid[None, :], _dot(q, tl.trans(k)) * SCALE, 0.0)
                dgate += tl.sum(tl.maximum(scaled, 0.0, propagate_nan=tl.PropagateNan.ALL) * ds[None, :], 1)
                grad = tl.where(scaled <= 0.0, 0.0, (ds[None, :] * gate[:, None]) * SCALE)
            dq += _dot(grad, k)
            dk = _dot(tl.trans(grad), q)
            row = (batch * SEQ + keys) * (H // GROUP) + kv_head
            tl.atomic_add(
                Dk + row[:, None] * D + dims[None, :], dk, valid[:, None] & (dims[None, :] < D), sem="relaxed"
            )
        else:
            logits = _dot(q, tl.trans(k))
            tl.store(addr, logits, head_mask[:, None] & (slots[None, :] < COUNT))
    if BACKWARD:
        # The recorder of a long row passes views of its row-wide buffers, strided over the batch.
        tl.store(Dq + batch * DQS[0] + query * DQS[1] + heads[:, None] * DQS[2] + dims[None, :] * DQS[3], dq, q_mask)
        if Gates is not None:
            tl.store(Dgates + batch * DWS[0] + query * DWS[1] + heads * DWS[2], dgate, head_mask)


def _launch(
    q: torch.Tensor,
    k: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    dq: torch.Tensor | None,
    dk: torch.Tensor | None,
    gates: torch.Tensor | None = None,
    dgates: torch.Tensor | None = None,
    upstream: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    batch, chunk, heads, dim = q.shape
    group = heads // k.size(2)
    tile_heads = max(16, min(32, triton.next_power_of_2(group)))
    wide = (
        dq is None
        and q.dtype == torch.bfloat16
        and dim == 128
        and group == 4
        and ids.size(-1) >= 512
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    )
    grid = (chunk, k.size(2) * triton.cdiv(group, tile_heads), batch)
    with torch.cuda.device(q.device):
        cast(Callable[..., None], _selected_dots_kernel[grid])(
            q,
            k,
            ids,
            scores,
            dq,
            dk,
            gates,
            dgates,
            upstream,
            () if gates is None else gates.stride(),
            () if dq is None else dq.stride(),
            () if dgates is None else dgates.stride(),
            k.size(1),
            heads,
            group,
            ids.size(-1),
            dim,
            q.stride(),
            k.stride(),
            ids.stride(),
            scores.stride(),
            max(16, triton.next_power_of_2(dim)),
            tile_heads,
            64 if wide else 32,
            dq is not None,
            scale,
        )


class _SelectedDots(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        out = q.new_empty((*q.shape[:3], ids.size(-1)), dtype=torch.float32)
        _launch(q, k, ids, out, None, None)
        ctx.save_for_backward(q, k, ids)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        (grad,) = grad_outputs
        q, k, ids = ctx.saved_tensors
        dq = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
        _launch(q, k, ids, grad, dq, dk)
        return dq.to(q.dtype), dk.to(k.dtype), None


def supports_selected_dots(q: torch.Tensor) -> bool:
    """Returns whether selected dot products can accumulate gradients in Triton.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.

    Returns:
        Whether ``selected_dots`` uses the Triton kernel for these queries.
    """
    return supports_sparse_triton(q) and q.size(-1) <= 512 and not torch.are_deterministic_algorithms_enabled()


def selected_dots(q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Computes per-head query-key dot products for selected token indices.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Keys. Shape: ``(batch, num_keys, kv_heads, head_dim)``.
        ids: Selected keys of each query. Negative and out-of-range IDs get a zero score.
            Shape: ``(batch, seq_len, count)``.

    Returns:
        fp32 scores. Shape: ``(batch, seq_len, heads, count)``.
    """
    if not k.size(1):
        zero = q.flatten()[:0].float().sum() + k.flatten()[:0].float().sum()
        return zero.expand(*q.shape[:3], ids.size(-1))
    if supports_selected_dots(q):
        return _SelectedDots.apply(q, k, ids)
    b, rows, heads, d = q.shape
    valid = (ids >= 0) & (ids < k.size(1))
    indices = ids.long().clamp(0, k.size(1) - 1)
    # Accumulate shared-key gradients in fp32. Detached teachers need only the selected rows in fp32.
    keys = k.float() if torch.is_grad_enabled() and k.requires_grad else k
    gathered = keys[torch.arange(b, device=q.device)[:, None, None], indices].float()
    gathered.masked_fill_(~valid[..., None, None], 0.0)
    with torch.autocast(q.device.type, enabled=False):
        dots = torch.einsum(
            "brhgd,brlhd->brhgl", q.float().reshape(b, rows, k.size(2), heads // k.size(2), d), gathered
        )
    return dots.flatten(2, 3).masked_fill(~valid[:, :, None], 0.0)
