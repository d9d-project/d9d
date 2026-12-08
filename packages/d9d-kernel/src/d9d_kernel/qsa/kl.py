"""Block KL over the selected Qwen microblocks, with one shared fp32 buffer for pooled-key gradients."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ..dsa.scores import _dot
from ..dsa.selected_scores import selected_dots


@triton.jit
def _reduce(
    Student: tl.tensor,
    Teacher: tl.tensor,
    Blocks: tl.tensor,
    Tokens: tl.tensor,
    Loss: tl.tensor,
    Grad: tl.tensor,
    N: tl.constexpr,
    POOL: tl.constexpr,
    START: tl.tensor,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    INDEX_HEADS: tl.constexpr,
    BC: tl.constexpr,
    BI: tl.constexpr,
    BH: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    src = batch * ROWS + row
    dst = batch * N + START + row
    slot = tl.arange(0, BC)
    token = tl.arange(0, BC * 4)
    head = tl.arange(0, BH)
    tail = tl.arange(0, 4)
    block = tl.load(Blocks + dst * C + slot, slot < C, -1)
    valid = (block >= 0) & (block < POOL)
    visible = tl.load(Tokens + dst * (4 * C + 3) + token, token < 4 * C, -1) >= 0
    has_tail = tl.load(Tokens + dst * (4 * C + 3) + 4 * C + tail, tail < 3, -1) >= 0
    # Mix normalized head probabilities in log space, including the tail in each normalizer.
    peak = tl.full((BC * 4,), -float("inf"), tl.float32)
    mass = tl.full((BC * 4,), 0, tl.float32)
    bad_teacher = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(H, BH)):
        h = tile * BH + head
        ptr = Teacher + (src * H + h[:, None]) * (4 * C + 3)
        logits = tl.load(ptr + token[None, :], (h < H)[:, None] & visible[None, :], -float("inf")) * SCALE
        rest = tl.load(ptr + 4 * C + tail[None, :], (h < H)[:, None] & has_tail[None, :], -float("inf")) * SCALE
        m = tl.maximum(tl.max(logits, 1), tl.max(rest, 1))
        invalid = (
            (tl.sum(libdevice.isnan(logits).to(tl.int32), 1) > 0)
            | (tl.sum(libdevice.isnan(rest).to(tl.int32), 1) > 0)
            | (tl.abs(m) == float("inf"))
        )
        bad_teacher |= tl.max(((h < H) & invalid).to(tl.int32), 0)
        m = tl.where(m == -float("inf"), 0.0, m)
        den = tl.sum(tl.exp(logits - m[:, None]), 1) + tl.sum(tl.exp(rest - m[:, None]), 1)
        logp = (logits - m[:, None]) - tl.log(tl.where(den > 0, den, 1.0))[:, None]
        high = tl.maximum(peak, tl.max(logp, 0))
        safe = tl.where(high == -float("inf"), 0.0, high)
        mass = mass * tl.exp(peak - safe) + tl.sum(tl.exp(logp - safe[None, :]), 0)
        peak = high
    block_target = tl.max((peak + tl.log(mass)).reshape(BC, 4), 1)
    maximum = tl.max(block_target, 0)
    target = tl.exp(block_target - tl.where(maximum == -float("inf"), 0.0, maximum))
    target /= tl.maximum(tl.sum(target, 0), 1.0)
    target = tl.where(valid & (bad_teacher != 0), float("nan"), target)
    ih = tl.arange(0, BI)
    dots = tl.load(
        Student + (src * INDEX_HEADS + ih[:, None]) * C + slot[None, :],
        (ih < INDEX_HEADS)[:, None] & valid[None, :],
        0.0,
    )
    logits = tl.where(valid, tl.sum(tl.maximum(dots, 0.0, propagate_nan=tl.PropagateNan.ALL), 0), -float("inf"))
    highest = tl.max(logits, 0)
    shifted = logits - tl.where(highest == -float("inf"), 0.0, highest)
    denom = tl.maximum(tl.sum(tl.exp(shifted), 0), 1.0, propagate_nan=tl.PropagateNan.ALL)
    logp = shifted - tl.log(denom)
    tl.store(Loss + dst, tl.sum(tl.where(target <= 0, 0.0, target * (tl.log(target) - logp)), 0))
    if Grad is not None:
        tl.store(Grad + dst * C + slot, tl.exp(logp) - target, slot < C)


@triton.jit
def _gradient(
    Q: tl.tensor,
    K: tl.tensor,
    IDs: tl.tensor,
    Ds: tl.tensor,
    Up: tl.tensor,
    Dq: tl.tensor,
    Dk: tl.tensor,
    N: tl.constexpr,
    M: tl.constexpr,
    INDEX_HEADS: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BI: tl.constexpr,
    BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    h = tl.arange(0, BI)
    d = tl.arange(0, BD)
    qptr = ((batch * N + row) * INDEX_HEADS + h[:, None]) * D + d[None, :]
    active = (h < INDEX_HEADS)[:, None] & (d < D)[None, :]
    q = tl.load(Q + qptr, active, 0.0)
    dq = tl.full((BI, BD), 0.0, tl.float32)
    upstream = tl.load(Up)
    for tile in range(tl.cdiv(C, 32)):
        slot = tile * 32 + tl.arange(0, 32)
        ids = tl.load(IDs + (batch * N + row) * C + slot, slot < C, -1)
        valid = (ids >= 0) & (ids < M)
        mask = valid[:, None] & (d < D)[None, :]
        addr = (batch * M + ids[:, None]) * D + d[None, :]
        k = tl.load(K + addr, mask, 0.0)
        dot = tl.dot(q, tl.trans(k))
        ds = tl.load(Ds + (batch * N + row) * C + slot, valid, 0.0) * upstream
        g = tl.where(dot <= 0.0, 0.0, ds[None, :])
        dq += _dot(g, k)
        tl.atomic_add(Dk + addr, _dot(tl.trans(g), q), mask, sem="relaxed")
    tl.store(Dq + qptr, dq, active)


class _BlockGradient(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, k: torch.Tensor, blocks: torch.Tensor, loss: torch.Tensor, ds: torch.Tensor | None
    ) -> torch.Tensor:
        ctx.save_for_backward(q, k, blocks, ds)
        return loss

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        q, k, blocks, ds = ctx.saved_tensors
        b, n, i, d = q.shape
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k, dtype=torch.float32)
        with torch.cuda.device(q.device):
            cast(Callable[..., None], _gradient[n, b])(
                q,
                k,
                blocks,
                ds,
                grad_outputs[0],
                dq,
                dk,
                n,
                k.size(1),
                i,
                d,
                blocks.size(-1),
                max(16, triton.next_power_of_2(i)),
                max(16, triton.next_power_of_2(d)),
            )
        return dq, dk.to(k.dtype), None, None, None


class SelectedBlockKL:
    """The recorder of the block KL that distills consecutive rows as their detached teacher scores become available."""

    def __init__(self, q: torch.Tensor, k: torch.Tensor, blocks: torch.Tensor, tokens: torch.Tensor, scale: float):
        """Constructs the ``SelectedBlockKL`` object.

        Args:
            q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
            k: Pooled block keys. Shape: ``(batch, num_blocks, index_head_dim)``.
            blocks: Selected blocks of each query. Shape: ``(batch, seq_len, count)``.
            tokens: Tokens of the selected blocks followed by the three visible-tail slots.
                Shape: ``(batch, seq_len, count * 4 + 3)``.
            scale: Multiplier for the teacher logits.
        """
        self.q, self.k = q.contiguous(), k.contiguous()
        self.blocks, self.tokens, self.scale = blocks.contiguous(), tokens.contiguous(), scale
        self.loss: torch.Tensor | None = None
        self.ds: torch.Tensor | None = None
        self.needs_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad)

    def consume(self, teacher: torch.Tensor, start: int) -> None:
        """Consumes a chunk of unscaled attention logits in token, head, selected-slot order.

        Args:
            teacher: Attention logits of the selected tokens. Shape: ``(batch, rows, heads, count * 4 + 3)``.
            start: Position of the first query row.
        """
        b, n, i, _ = self.q.shape
        c, h, rows = self.blocks.size(-1), teacher.size(2), teacher.size(1)
        if self.loss is None:
            self.loss = self.q.new_empty((b, n), dtype=torch.float32)
            if self.needs_grad:
                self.ds = self.loss.new_empty(self.blocks.shape)
        student = selected_dots(
            self.q[:, start : start + rows], self.k.unsqueeze(2), self.blocks[:, start : start + rows]
        )
        with torch.cuda.device(self.q.device):
            cast(Callable[..., None], _reduce[rows, b])(
                student,
                teacher,
                self.blocks,
                self.tokens,
                self.loss,
                self.ds,
                n,
                self.k.size(1),
                start,
                rows,
                c,
                h,
                i,
                triton.next_power_of_2(c),
                triton.next_power_of_2(i),
                min(4, triton.next_power_of_2(h)),
                self.scale,
            )

    def finish(self) -> torch.Tensor:
        """Returns the mean block KL with its pooled indexer gradients.

        Raises:
            RuntimeError: If no teacher rows were consumed.
        """
        if self.loss is None:
            raise RuntimeError("No teacher scores were consumed. Call consume() first.")
        return _BlockGradient.apply(self.q, self.k, self.blocks, self.loss.sum(), self.ds) / self.loss.numel()


def selected_block_kl(
    q: torch.Tensor,
    k: torch.Tensor,
    tq: torch.Tensor,
    tk: torch.Tensor,
    blocks: torch.Tensor,
    tokens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Returns the mean block KL with a detached attention teacher.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Pooled block keys. Shape: ``(batch, num_blocks, index_head_dim)``.
        tq: Attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        tk: Attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        blocks: Selected blocks of each query. Shape: ``(batch, seq_len, count)``.
        tokens: Tokens of the selected blocks followed by the three visible-tail slots.
            Shape: ``(batch, seq_len, count * 4 + 3)``.
        scale: Multiplier for the teacher logits.

    Returns:
        The scalar mean block KL over all queries.
    """
    recorder = SelectedBlockKL(q, k, blocks, tokens, scale)
    # Backward needs one scalar per block. Reuse the per-head teacher workspace between query chunks.
    width = max(tq.size(2) * tokens.size(-1), q.size(2) * blocks.size(-1))
    chunk = max(1, (1 << 25) // (q.size(0) * width))
    with torch.no_grad():
        for start in range(0, q.size(1), chunk):
            end = min(start + chunk, q.size(1))
            recorder.consume(selected_dots(tq[:, start:end], tk, tokens[:, start:end]), start)
    return recorder.finish()
