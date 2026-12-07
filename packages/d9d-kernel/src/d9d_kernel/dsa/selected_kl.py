"""Sparse indexer KL on the selected keys of a query chunk."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

from .selected_scores import _launch, selected_dots

MAX_KL_KEYS = 4096


@triton.jit
def _maximum(a: tl.tensor, b: tl.tensor) -> tl.tensor:
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _kl_rows(
    Student: tl.tensor,
    Teacher: tl.tensor,
    Gates: tl.tensor,
    Ids: tl.tensor,
    Bias: tl.tensor,
    Loss: tl.tensor,
    Ds: tl.tensor,
    SEQ: tl.constexpr,
    CHUNK: tl.constexpr,
    COUNT: tl.constexpr,
    H: tl.constexpr,
    INDEX_HEADS: tl.constexpr,
    STUDENT_SCALE: tl.constexpr,
    IS: tl.constexpr,
    WS: tl.constexpr,
    BS: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BI: tl.constexpr,
    BK: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    row = batch * CHUNK + query
    slots = tl.arange(0, BK).to(tl.int64)
    keys = tl.load(Ids + batch * IS[0] + query * IS[1] + slots * IS[2], slots < COUNT, -1)
    valid = (keys >= 0) & (keys < SEQ)
    student = tl.full((BK,), 0.0, tl.float32)
    for tile in range(tl.cdiv(INDEX_HEADS, BI)):
        heads = tile * BI + tl.arange(0, BI).to(tl.int64)
        gates = tl.load(Gates + batch * WS[0] + query * WS[1] + heads * WS[2], heads < INDEX_HEADS, 0)
        dots = tl.load(
            Student + (row * INDEX_HEADS + heads[:, None]) * COUNT + slots[None, :],
            (heads[:, None] < INDEX_HEADS) & valid[None, :],
            0,
        )
        student += tl.sum(tl.maximum(dots * STUDENT_SCALE, 0.0, propagate_nan=tl.PropagateNan.ALL) * gates[:, None], 0)

    target = tl.full((BK,), 0.0, tl.float32)
    active_heads = tl.full((), 0, tl.int32)
    max_bias = tl.full((BK,), -float("inf"), tl.float32)
    for tile in range(tl.cdiv(H, BH)):
        heads = tile * BH + tl.arange(0, BH).to(tl.int64)
        mask = (heads[:, None] < H) & valid[None, :]
        teacher = tl.load(Teacher + (row * H + heads[:, None]) * COUNT + slots[None, :], mask, 0) * SCALE
        if Bias is not None:
            bias = tl.load(
                Bias + batch * BS[0] + query * BS[2] + heads[:, None] * BS[1] + keys[None, :].to(tl.int64) * BS[3],
                mask,
                -float("inf"),
            ).to(tl.float32)
            teacher += bias
            max_bias = tl.maximum(max_bias, tl.reduce(bias, 0, _maximum), propagate_nan=tl.PropagateNan.ALL)
        teacher = tl.where(mask, teacher, -float("inf"))
        peak = tl.reduce(teacher, 1, _maximum)
        active = peak != -float("inf")
        p = tl.exp(teacher - tl.where(active, peak, 0.0)[:, None])
        p /= tl.where(active, tl.sum(p, 1), 1.0)[:, None]
        target += tl.sum(p, 0)
        active_heads += tl.sum(active.to(tl.int32), 0)
    target /= tl.maximum(active_heads, 1)
    if Bias is not None:
        student += max_bias

    student = tl.where(valid, student, -float("inf"))
    student_max = tl.reduce(student, 0, _maximum)
    empty = student_max == -float("inf")
    shifted = student - tl.where(empty, 0.0, student_max)
    exp_s = tl.exp(shifted)
    denom = tl.where(empty, 1.0, tl.sum(exp_s, 0))
    log_p = tl.where(empty, -tl.log(COUNT * 1.0), shifted - tl.log(denom))
    tl.store(Loss + row, tl.sum(tl.where(target <= 0.0, 0.0, target * (tl.log(target) - log_p)), 0))
    if Ds is not None:
        # The target has zero mass when every teacher head is masked.
        tl.store(
            Ds + row * COUNT + slots, tl.where(empty, 0.0, exp_s / denom * tl.sum(target, 0) - target), slots < COUNT
        )


class _SelectedKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        gates: torch.Tensor,
        ids: torch.Tensor,
        teacher: torch.Tensor,
        bias: torch.Tensor | None,
        scale: float,
        student_scale: float,
    ) -> torch.Tensor:
        batch, chunk, index_heads, _ = q.shape
        heads, count = teacher.shape[-2:]
        dots = selected_dots(q, k.unsqueeze(2), ids)
        loss = q.new_empty((batch, chunk), dtype=torch.float32)
        ds = loss.new_empty((batch, chunk, count)) if any(ctx.needs_input_grad[:3]) else None
        key_tile = triton.next_power_of_2(count)
        # Limit the head-by-key tile while keeping every selected key in the softmax row.
        head_tile = 32768 // key_tile
        with torch.cuda.device(q.device):
            cast(Callable[..., None], _kl_rows[chunk, batch])(
                dots,
                teacher,
                gates,
                ids,
                bias,
                loss,
                ds,
                k.size(1),
                chunk,
                count,
                heads,
                index_heads,
                student_scale,
                ids.stride(),
                gates.stride(),
                () if bias is None else bias.expand(batch, heads, chunk, k.size(1)).stride(),
                scale,
                min(head_tile, triton.next_power_of_2(heads)),
                min(head_tile, triton.next_power_of_2(index_heads)),
                key_tile,
            )
        ctx.student_scale = student_scale
        ctx.save_for_backward(q, k, gates, ids, ds)
        return loss.sum()

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None]:
        q, k, gates, ids, ds = ctx.saved_tensors
        dq = q.new_empty(q.shape)
        dk = k.new_zeros(k.shape, dtype=torch.float32)
        dw = gates.new_empty(gates.shape)
        _launch(q, k.unsqueeze(2), ids, ds.unsqueeze(2), dq, dk, gates, dw, grad_outputs[0], ctx.student_scale)
        return dq, dk.to(k.dtype), dw, None, None, None, None, None


def selected_kl(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    ids: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Sums the indexer KL over a chunk of queries with detached per-head teacher dot products.

    Returns:
        Scalar fp32 divergence on the selected keys.
    """
    with torch.no_grad():
        teacher = selected_dots(teacher_q, teacher_k, ids)
    return _SelectedKL.apply(q, k, gates, ids, teacher, bias, scale, q.size(-1) ** -0.5)


def _gated_kl_from_logits(
    q: torch.Tensor, k: torch.Tensor, gates: torch.Tensor, ids: torch.Tensor, teacher: torch.Tensor
) -> torch.Tensor:
    """Returns the summed KL for unscaled, gated student dots and one teacher logit per selected key."""
    return _SelectedKL.apply(q, k, gates, ids, teacher.contiguous().unsqueeze(2), None, 1.0, 1.0)
