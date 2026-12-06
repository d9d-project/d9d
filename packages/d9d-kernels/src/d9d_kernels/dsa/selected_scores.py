"""Dot products over selected tokens for the auxiliary indexer objective."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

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
    CHUNK: tl.constexpr,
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
                ds = tl.load(Scores + (batch * CHUNK + query) * COUNT + slots, valid, 0) * upstream
                scaled = _dot(q, tl.trans(k)) * (D**-0.5)
                dgate += tl.sum(tl.maximum(scaled, 0.0, propagate_nan=tl.PropagateNan.ALL) * ds[None, :], 1)
                grad = tl.where(scaled <= 0.0, 0.0, (ds[None, :] * gate[:, None]) * (D**-0.5))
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
        row = (batch * CHUNK + query) * H + heads
        tl.store(Dq + row[:, None] * D + dims[None, :], dq, q_mask)
        if Gates is not None:
            tl.store(Dgates + row, dgate, head_mask)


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
) -> None:
    batch, chunk, heads, dim = q.shape
    group = heads // k.size(2)
    tile_heads = max(16, min(32, triton.next_power_of_2(group)))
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
            chunk,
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
            32,
            dq is not None,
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


def selected_dots(q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Computes per-head query-key dot products for selected token indices.

    Returns:
        Float32 scores. Shape: ``(batch, chunk, heads, top_k)``.
    """
    return _SelectedDots.apply(q, k, ids)
