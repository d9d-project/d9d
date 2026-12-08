"""Block-major accumulation for MiniMax training on Hopper."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

from ..dsa.attention import _indexed_forward
from ..dsa.backward import _backward_group
from ..dsa.device import supports_sparse_triton


@triton.jit
def _closed_backward(
    Q: tl.tensor,
    K: tl.tensor,
    V: tl.tensor,
    Out: tl.tensor,
    Grad: tl.tensor,
    Lse: tl.tensor,
    Starts: tl.tensor,
    Order: tl.tensor,
    Dq: tl.tensor,
    Dk: tl.tensor,
    Dv: tl.tensor,
    PAIRS: tl.constexpr,
    COUNT: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    SCALE: tl.constexpr,
    QUERIES: tl.constexpr,
):
    lane = tl.arange(0, QUERIES * GROUP)
    pair = tl.program_id(0).to(tl.int64) * QUERIES + lane // GROUP
    start = tl.load(Starts + pair, pair < PAIRS, -1)
    query = tl.load(Order + pair, pair < PAIRS, 0) // COUNT
    head = lane % GROUP
    dims = tl.arange(0, D)
    token = tl.arange(0, BLOCK)
    block = tl.max(start, 0)
    # Sorting puts queries that share a KV block together. A tile can straddle two or more blocks.
    while block >= 0:
        active = start == block
        keys = block.to(tl.int64) + token
        q = tl.load(Q + query[:, None] * QS[1] + head[:, None] * QS[2] + dims[None, :] * QS[3], active[:, None], 0)
        grad = tl.load(
            Grad + query[:, None] * GS[1] + head[:, None] * GS[2] + dims[None, :] * GS[3], active[:, None], 0
        )
        out = tl.load(Out + (query[:, None] * GROUP + head[:, None]) * D + dims[None, :], active[:, None], 0)
        lse = tl.load(Lse + query * GROUP + head, active, 0)
        k = tl.load(K + keys[:, None] * KS[1] + dims[None, :] * KS[3])
        v = tl.load(V + keys[:, None] * VS[1] + dims[None, :] * VS[3])
        p = tl.where(active[:, None], tl.exp(tl.dot(q, tl.trans(k)) * SCALE - lse[:, None]), 0.0)
        delta = tl.sum(grad.to(tl.float32) * out.to(tl.float32), 1)
        ds = tl.where(active[:, None], p * (tl.dot(grad, tl.trans(v)) - delta[:, None]) * SCALE, 0.0).to(q.dtype)
        dq = tl.dot(ds, k)
        dk = tl.dot(tl.trans(ds), q)
        dv = tl.dot(tl.trans(p.to(grad.dtype)), grad)
        tl.atomic_add(
            Dq + (query[:, None] * GROUP + head[:, None]) * D + dims[None, :], dq, active[:, None], sem="relaxed"
        )
        tl.atomic_add(Dk + keys[:, None] * D + dims[None, :], dk, sem="relaxed")
        tl.atomic_add(Dv + keys[:, None] * D + dims[None, :], dv, sem="relaxed")
        block = tl.max(tl.where(start < block, start, -1), 0)


class _BlockAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ids: torch.Tensor,
        starts: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        with torch.cuda.device(q.device):
            out, lse, _, _ = _indexed_forward(q, k, v, ids, None, scale)
        ctx.save_for_backward(q, k, v, starts, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        (grad,) = grad_outputs
        q, k, v, starts, out, lse = ctx.saved_tensors
        _, seq, heads, dim = q.shape
        block = 128
        positions = torch.arange(seq, device=q.device, dtype=starts.dtype)[:, None]
        closed = (starts >= 0) & (starts <= positions - (block - 1))
        # The current partial block has a different causal mask per query. Run it with the row-oriented kernel.
        current = starts.masked_fill(closed | (starts > positions), -1).amax(-1)
        ids = current[..., None] + torch.arange(block, device=q.device, dtype=starts.dtype)
        ids.masked_fill_((current[..., None] < 0) | (ids > positions), -1)
        sorted_starts, order = starts.masked_fill(~closed, -1).reshape(-1).sort()
        dq = torch.empty(q.shape, dtype=torch.float32, device=q.device)
        dk = torch.zeros(k.shape, dtype=torch.float32, device=q.device)
        dv = torch.zeros(v.shape, dtype=torch.float32, device=q.device)
        with torch.cuda.device(q.device):
            cast(Callable[..., None], _backward_group[seq, 1, 1])(
                q,
                k,
                v,
                ids,
                None,
                out,
                lse,
                grad,
                dk,
                dv,
                seq,
                heads,
                heads,
                block,
                dim,
                dim,
                q.stride(),
                k.stride(),
                v.stride(),
                grad.stride(),
                (),
                ctx.scale,
                dim,
                dim,
                dq,
                TILE=32,
                HEADS=16,
                TMA=False,
                INTERLEAVE=1,
                QUERY_START=0,
                SPLITS=1,
                HEAD_MAJOR_GRAD=False,
                QUERY_CHUNK=seq,
                num_warps=2,
            )
            pairs = sorted_starts.numel()
            cast(Callable[..., None], _closed_backward[triton.cdiv(pairs, 16),])(
                q,
                k,
                v,
                out,
                grad,
                lse,
                sorted_starts,
                order,
                dq,
                dk,
                dv,
                pairs,
                starts.size(-1),
                heads,
                dim,
                block,
                q.stride(),
                k.stride(),
                v.stride(),
                grad.stride(),
                ctx.scale,
                16,
                num_warps=8,
            )
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None


def supports_block_backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int) -> bool:
    """Returns whether the block-major backward supports these projected tensors on Hopper.

    Args:
        q: Projected queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Projected keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        v: Projected values. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        block: Number of tokens in one block.

    Returns:
        Whether ``block_attention`` supports the inputs.
    """
    return (
        supports_sparse_triton(q)
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.size(0) == 1
        and q.size(2) == 4 * k.size(2)
        and q.size(-1) == k.size(-1) == v.size(-1) == block == 128
        and not torch.are_deterministic_algorithms_enabled()
    )


def block_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ids: torch.Tensor, starts: torch.Tensor, scale: float
) -> torch.Tensor:
    """Attends to the router's unique closed blocks and single current block for one KV group.

    Args:
        q: Projected queries of the KV group. Shape: ``(1, seq_len, 4, 128)``.
        k: Projected keys of the KV group. Shape: ``(1, seq_len, 1, 128)``.
        v: Projected values of the KV group. Shape: ``(1, seq_len, 1, 128)``.
        ids: Tokens of the selected blocks, 128 for each block. Shape: ``(1, seq_len, num_blocks * 128)``.
        starts: First token of each selected block. Shape: ``(1, seq_len, num_blocks)``.
        scale: Multiplier for the query-key dot product.

    Returns:
        The attended values for one KV group. Shape: ``(1, seq_len, 4, 128)``.

    Raises:
        ValueError: If the projected tensors or block metadata are incompatible.
    """
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.shape != k.shape
        or k.shape[:2] != q.shape[:2]
        or k.size(2) != 1
        or starts.ndim != 3
        or starts.shape[:2] != q.shape[:2]
        or not starts.size(-1)
        or ids.shape != (*starts.shape[:2], starts.size(-1) * 128)
        or any(t.device != q.device for t in (k, v, starts, ids))
        or any(t.dtype not in {torch.int32, torch.int64} for t in (starts, ids))
        or not supports_block_backward(q, k, v, 128)
    ):
        raise ValueError(
            "Expected bf16 q of shape (1, seq_len, 4, 128), k and v of shape (1, seq_len, 1, 128), integer starts "
            "of shape (1, seq_len, num_blocks) and integer ids of shape (1, seq_len, num_blocks * 128) on one "
            "Hopper device with deterministic algorithms disabled, got "
            f"q ({tuple(q.shape)}, {q.dtype}), k ({tuple(k.shape)}, {k.dtype}), "
            f"v ({tuple(v.shape)}, {v.dtype}), starts ({tuple(starts.shape)}, {starts.dtype}) "
            f"and ids ({tuple(ids.shape)}, {ids.dtype})."
        )
    return _BlockAttention.apply(q, k, v, ids.contiguous(), starts, scale)
