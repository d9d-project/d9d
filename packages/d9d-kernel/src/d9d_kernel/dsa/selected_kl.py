"""Sparse indexer KL on the selected keys of a query chunk."""

from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl

from .selected_scores import _launch, selected_dots

MAX_KL_KEYS = 4096
# The indexed attention kernel hands its logits to a recorder only for this number of selected keys.
RECORDED_KEYS = 2048


def supports_recording(q: torch.Tensor, ids: torch.Tensor) -> bool:
    """Returns whether a ``SelectedIndexerKL`` can take the teacher logits of these index projections.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        ids: Selected keys. Shape: ``(batch, seq_len, count)``.

    Returns:
        Whether a ``SelectedIndexerKL`` supports the inputs.
    """
    return ids.size(-1) == RECORDED_KEYS and q.dtype == torch.bfloat16 and q.size(-1) <= 256


def prefers_streamed_kl(q: torch.Tensor) -> bool:
    """Returns whether ``stream_selected_kl`` beats checkpointed query chunks for these index projections.

    It does on H100 for bf16 projections.

    Args:
        q: Index queries.

    Returns:
        Whether ``stream_selected_kl`` is faster.
    """
    return q.is_cuda and q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device) == (9, 0)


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


def _selected_rows(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    ids: torch.Tensor,
    teacher: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    student_scale: float,
    *,
    needs_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch, chunk, index_heads, _ = q.shape
    heads, count = teacher.shape[-2:]
    dots = selected_dots(q, k.unsqueeze(2), ids)
    loss = q.new_empty((batch, chunk), dtype=torch.float32)
    ds = loss.new_empty((batch, chunk, count)) if needs_grad else None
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
    return loss, ds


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
        loss, ds = _selected_rows(
            q, k, gates, ids, teacher, bias, scale, student_scale, needs_grad=any(ctx.needs_input_grad[:3])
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

    The teacher distribution of a query is the softmax of its biased and scaled attention logits over the selected
    keys, averaged over the heads. The student distribution is the softmax of the sum over the index heads of the
    gated ReLU of the scaled index dots.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Index keys. Shape: ``(batch, num_keys, index_head_dim)``.
        gates: Weight of each index head. Shape: ``(batch, seq_len, index_heads)``.
        ids: Selected keys. The loss skips negative and out-of-range IDs. Shape: ``(batch, seq_len, count)``.
        teacher_q: Attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        teacher_k: Attention keys. Shape: ``(batch, num_keys, kv_heads, head_dim)``.
        bias: Additive attention bias that broadcasts to ``(batch, heads, seq_len, num_keys)``, or ``None``.
        scale: Multiplier for the teacher dot products.

    Returns:
        Scalar fp32 divergence on the selected keys.
    """
    with torch.no_grad():
        teacher = selected_dots(teacher_q, teacher_k, ids)
    return _SelectedKL.apply(q, k, gates, ids, teacher, bias, scale, q.size(-1) ** -0.5)


def gated_kl_from_logits(
    q: torch.Tensor, k: torch.Tensor, gates: torch.Tensor, ids: torch.Tensor, teacher: torch.Tensor
) -> torch.Tensor:
    """Returns the summed KL for unscaled, gated student dots and one teacher logit per selected key.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Index keys. Shape: ``(batch, num_keys, index_head_dim)``.
        gates: Weight of each index head. Shape: ``(batch, seq_len, index_heads)``.
        ids: Selected keys. The loss skips negative and out-of-range IDs. Shape: ``(batch, seq_len, count)``.
        teacher: Teacher logit of each selected key. Shape: ``(batch, seq_len, count)``.

    Returns:
        Scalar fp32 divergence on the selected keys.
    """
    return _SelectedKL.apply(q, k, gates, ids, teacher.contiguous().unsqueeze(2), None, 1.0, 1.0)


class _ApplyGradient(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        loss: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        gates: torch.Tensor,
        dq: torch.Tensor,
        dk: torch.Tensor,
        dw: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(dq, dk, dw)
        ctx.dtypes = q.dtype, k.dtype, gates.dtype
        return loss / (q.size(0) * q.size(1))

    @staticmethod
    def backward(
        ctx: Any, *outputs: torch.Tensor
    ) -> tuple[None, torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        dq, dk, dw = ctx.saved_tensors
        return (
            None,
            (dq * outputs[0]).to(ctx.dtypes[0]),
            (dk * outputs[0]).to(ctx.dtypes[1]),
            (dw * outputs[0]).to(ctx.dtypes[2]),
            None,
            None,
            None,
        )


class SelectedIndexerKL:
    """The recorder of the mean KL over all queries and its indexer derivatives while teacher scores are live."""

    def __init__(self, q: torch.Tensor, k: torch.Tensor, gates: torch.Tensor, ids: torch.Tensor, scale: float):
        """Constructs the ``SelectedIndexerKL`` object.

        Args:
            q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
            k: Index keys. Shape: ``(batch, num_keys, index_head_dim)``.
            gates: Weight of each index head. Shape: ``(batch, seq_len, index_heads)``.
            ids: Selected keys. Shape: ``(batch, seq_len, count)``.
            scale: Multiplier for the teacher dot products.
        """
        self.q, self.k, self.gates, self.ids, self.scale = q, k, gates, ids, scale
        self.loss: torch.Tensor | None = None

    def consume(self, teacher: torch.Tensor, start: int) -> None:
        """Consumes detached, unscaled teacher dots for consecutive query rows.

        Args:
            teacher: Teacher dots of the selected keys. Shape: ``(batch, rows, heads, count)``.
            start: Position of the first query row.
        """
        if self.loss is None:
            self.loss = self.q.new_zeros((), dtype=torch.float32)
            self.dq = self.q.new_empty(self.q.shape, dtype=torch.float32)
            self.dk = self.k.new_zeros(self.k.shape, dtype=torch.float32)
            self.dw = self.gates.new_empty(self.gates.shape, dtype=torch.float32)
            self.normalizer = self.loss.new_full((), 1 / (self.q.size(0) * self.q.size(1)))
        rows = slice(start, start + teacher.size(1))
        q, w, ids = self.q[:, rows], self.gates[:, rows], self.ids[:, rows]
        student_scale = q.size(-1) ** -0.5
        loss, ds = _selected_rows(q, self.k, w, ids, teacher, None, self.scale, student_scale, needs_grad=True)
        derivatives = cast(torch.Tensor, ds)
        self.loss += loss.sum()
        # One fp32 key-gradient buffer serves all chunks. Each query and gate has exactly one owner.
        _launch(
            q,
            self.k.unsqueeze(2),
            ids,
            derivatives.unsqueeze(2),
            self.dq[:, rows],
            self.dk,
            w,
            self.dw[:, rows],
            self.normalizer,
            student_scale,
        )

    def finish(self) -> torch.Tensor:
        """Returns the mean KL with its gradients attached to the indexer projections.

        Raises:
            RuntimeError: If no teacher rows were consumed.
        """
        if self.loss is None:
            raise RuntimeError("No teacher scores were consumed. Call consume() first.")
        return _ApplyGradient.apply(self.loss, self.q, self.k, self.gates, self.dq, self.dk, self.dw)


def stream_selected_kl(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    ids: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    scale: float,
    chunk: int,
) -> torch.Tensor:
    """Distills a long row without retaining per-edge derivatives or recomputing teacher logits.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, index_heads, index_head_dim)``.
        k: Index keys. Shape: ``(batch, num_keys, index_head_dim)``.
        gates: Weight of each index head. Shape: ``(batch, seq_len, index_heads)``.
        ids: Selected keys. Shape: ``(batch, seq_len, count)``.
        teacher_q: Attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        teacher_k: Attention keys. Shape: ``(batch, num_keys, kv_heads, head_dim)``.
        scale: Multiplier for the teacher dot products.
        chunk: Number of query rows of each teacher chunk.

    Returns:
        Mean KL over all queries.
    """
    recorder = SelectedIndexerKL(q, k, gates, ids, scale)
    with torch.no_grad():
        for start in range(0, q.size(1), chunk):
            end = min(start + chunk, q.size(1))
            recorder.consume(selected_dots(teacher_q[:, start:end], teacher_k, ids[:, start:end]), start)
    return recorder.finish()
