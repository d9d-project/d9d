"""MiniMax indexer scores for selected blocks."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

from ..dsa.scores import _dot
from ..dsa.selected_scores import _launch as _selected_rows
from ..dsa.selected_scores import selected_dots, supports_selected_dots


@triton.jit
def _closed_scores(
    Q: tl.tensor,
    K: tl.tensor,
    Starts: tl.tensor,
    Order: tl.tensor,
    Scores: tl.tensor,
    Dq: tl.tensor,
    Dk: tl.tensor,
    PAIRS: tl.constexpr,
    COUNT: tl.constexpr,
    SEQ: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    SS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    DIM: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    start = tl.load(Starts + pair, pair < PAIRS, -1)
    start = tl.where(start <= SEQ - BLOCK, start, -1)
    order = tl.load(Order + pair, pair < PAIRS, 0)
    row = order // COUNT
    offsets = tl.arange(0, BLOCK)
    slot = (order % COUNT)[:, None] * BLOCK + offsets[None, :]
    dims = tl.arange(0, DIM).to(tl.int64)
    block = tl.max(start, 0)
    # A sorted tile can span several blocks. Only rows selecting the same block share its keys.
    while block >= 0:
        active = start == block
        keys = block.to(tl.int64) + offsets
        q = tl.load(Q + row[:, None] * QS[0] + dims[None, :] * QS[1], active[:, None], 0)
        k = tl.load(K + keys[:, None] * KS[0] + dims[None, :] * KS[1]).to(q.dtype)
        address = Scores + row[:, None] * SS[0] + slot * SS[1]
        if Dq is None:
            tl.store(address, tl.dot(q, tl.trans(k)), active[:, None])
        else:
            grad = tl.load(address, active[:, None], 0).to(tl.float32)
            tl.atomic_add(Dq + row[:, None] * DIM + dims[None, :], _dot(grad, k), active[:, None], sem="relaxed")
            tl.atomic_add(Dk + keys[:, None] * DIM + dims[None, :], _dot(tl.trans(grad), q), sem="relaxed")
        block = tl.max(tl.where(start < block, start, -1), 0)


def _historical(
    q: torch.Tensor,
    k: torch.Tensor,
    starts: torch.Tensor,
    order: torch.Tensor,
    scores: torch.Tensor,
    dq: torch.Tensor | None = None,
    dk: torch.Tensor | None = None,
) -> None:
    q, k, scores = q[0, :, 0], k[0, :, 0], scores[0, :, 0]
    with torch.cuda.device(q.device):
        cast(Callable[..., None], _closed_scores[triton.cdiv(starts.numel(), 16),])(
            q,
            k,
            starts,
            order,
            scores,
            dq,
            dk,
            starts.numel(),
            scores.size(-1) // 128,
            k.size(0),
            q.stride(),
            k.stride(),
            scores.stride(),
            16,
            128,
            128,
        )


class _BlockIndexScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        starts, order = ids[..., :-128:128].reshape(-1).sort()
        current = ids[..., -128:]
        ctx.save_for_backward(q, k, starts, order, current)
        scores = q.new_zeros((*q.shape[:3], ids.size(-1)), dtype=torch.float32)
        _historical(q, k, starts, order, scores[..., :-128])
        _selected_rows(q, k, current, scores[..., -128:], None, None)
        return scores

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        (grad,) = grad_outputs
        q, k, starts, order, current = ctx.saved_tensors
        dq = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
        # The row kernel initializes dQ for the current block. Add all complete blocks before rounding.
        _selected_rows(q, k, current, grad[..., -128:], dq, dk)
        _historical(q, k, starts, order, grad[..., :-128], dq, dk)
        return dq.to(q.dtype), dk.to(k.dtype), None


def block_index_scores(q: torch.Tensor, k: torch.Tensor, ids: torch.Tensor, block: int) -> torch.Tensor:
    """Scores one index head on blocks from the MiniMax router, with the current block last.

    Historical blocks consist of consecutive visible tokens or padding. The current block can be partial.

    Args:
        q: Index queries of one head. Shape: ``(batch, seq_len, 1, head_dim)``.
        k: Index keys. Shape: ``(batch, num_keys, head_dim)``.
        ids: Tokens of the selected blocks, with the current block last. Shape: ``(batch, seq_len, count)``.
        block: Number of tokens in one block.

    Returns:
        fp32 dot products of the queries with the selected keys. Shape: ``(batch, seq_len, count)``.
    """
    if (
        q.shape == (1, ids.size(1), 1, 128)
        and k.shape == (1, k.size(1), 128)
        and ids.shape == (1, q.size(1), ids.size(-1))
        and ids.dtype in {torch.int32, torch.int64}
        and q.device == k.device == ids.device
        and block == 128
        and ids.size(-1) > block
        and ids.size(-1) % block == 0
        and q.size(1) >= 16
        and q.dtype == torch.bfloat16
        and supports_selected_dots(q)
        and torch.cuda.get_device_capability(q.device) == (9, 0)
    ):
        return _BlockIndexScores.apply(q, k.unsqueeze(2), ids).squeeze(2)
    return selected_dots(q, k.unsqueeze(2), ids).squeeze(2)
