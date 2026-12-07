from typing import Any

import torch
import triton
import triton.language as tl

_CONFIGS = [
    triton.Config({"BLOCK_ROWS": 2}, num_warps=2),
    triton.Config({"BLOCK_ROWS": 8}, num_warps=1),
    triton.Config({"BLOCK_ROWS": 16}, num_warps=1),
    triton.Config({"BLOCK_ROWS": 32}, num_warps=1),
    triton.Config({"BLOCK_ROWS": 32}, num_warps=2),
    triton.Config({"BLOCK_ROWS": 16}, num_warps=4),
    triton.Config({"BLOCK_ROWS": 128}, num_warps=8),
    triton.Config({"BLOCK_ROWS": 16}, num_warps=16),
]

_MAX_ELEMENTS_PER_THREAD = 64


def _prune_spilling_configs(
    configs: list[triton.Config], named_args: dict[str, Any], **kwargs: Any
) -> list[triton.Config]:
    # A config with more elements of a row block per thread spills registers to local memory, e.g. 128 rows of 256
    # columns on 8 warps. It is slow, and on an RTX 3090 with Triton 3.8, a later kernel that also spilled then faulted
    # with an illegal memory access.
    return [
        config
        for config in configs
        if config.kwargs["BLOCK_ROWS"] * kwargs["BLOCK_D"] <= _MAX_ELEMENTS_PER_THREAD * config.num_warps * 32
    ]


@triton.autotune(
    configs=_CONFIGS,
    key=["BLOCK_D", "HAS_B", "HAS_SINK"],
    prune_configs_by={"early_config_prune": _prune_spilling_configs},
)
@triton.jit
def _merge_kernel(
    out_a_ptr: tl.tensor,
    lse_a_ptr: tl.tensor,
    out_b_ptr: tl.tensor,
    lse_b_ptr: tl.tensor,
    sink_ptr: tl.tensor,
    out_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    total_q: int,
    num_heads: int,
    head_dim: int,
    sink_stride_h: int,
    sink_stride_q: int,
    HAS_B: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # A row is one query and head. The outputs are (total_q, num_heads, head_dim), the log-sum-exps
    # (num_heads, total_q).
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < total_q * num_heads
    query = rows // num_heads
    head = rows % num_heads
    lse_offsets = head * total_q + query

    lse_a = tl.load(lse_a_ptr + lse_offsets, mask=row_mask, other=float("-inf"))
    lse_max = lse_a
    if HAS_B:
        lse_b = tl.load(lse_b_ptr + lse_offsets, mask=row_mask, other=float("-inf"))
        lse_max = tl.maximum(lse_max, lse_b)
    if HAS_SINK:
        sink = tl.load(sink_ptr + head * sink_stride_h + query * sink_stride_q, mask=row_mask, other=float("-inf"))
        sink = sink.to(tl.float32)
        lse_max = tl.maximum(lse_max, sink)

    # A query that sees nothing has lse = -inf. Its weights must be zero, not exp(-inf + inf) = NaN.
    empty = lse_max == float("-inf")
    safe_max = tl.where(empty, 0.0, lse_max)
    sum_exp = tl.exp(lse_a - safe_max)
    if HAS_B:
        sum_exp += tl.exp(lse_b - safe_max)
    if HAS_SINK:
        sum_exp += tl.exp(sink - safe_max)
    lse = tl.where(empty, float("-inf"), safe_max + tl.log(sum_exp))
    safe_lse = tl.where(empty, 0.0, lse)

    cols = tl.arange(0, BLOCK_D)
    offsets = rows[:, None] * head_dim + cols[None, :]
    mask = row_mask[:, None] & (cols < head_dim)[None, :]
    out = tl.load(out_a_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * tl.exp(lse_a - safe_lse)[:, None]
    if HAS_B:
        out_b = tl.load(out_b_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out += out_b * tl.exp(lse_b - safe_lse)[:, None]

    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(lse_ptr + lse_offsets, lse, mask=row_mask)


def merge_attention(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    sink: torch.Tensor | None,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merges the attention results over disjoint keys of the same queries into one softmax.

    The sink is a key with the scaled score ``sink`` and a zero value.

    Args:
        out_a: The output of the first result. Shape: ``(total_q, num_heads, head_dim)``.
        lse_a: The log-sum-exp of the first result, in ``torch.float32``. Shape: ``(num_heads, total_q)``.
        out_b: The output of the second result, or ``None`` to merge only the sink.
            Shape: ``(total_q, num_heads, head_dim)``.
        lse_b: The log-sum-exp of the second result, or ``None`` with ``out_b``. Shape: ``(num_heads, total_q)``.
        sink: The scaled score of the sink, or ``None``. Shape: broadcastable to ``(num_heads, total_q)``.
        dtype: The dtype of the merged output.

    Returns:
        The merged output in ``dtype`` and the merged log-sum-exp in ``torch.float32``.

    Raises:
        ValueError: If only one of ``out_b`` and ``lse_b`` is set.
    """
    if (out_b is None) != (lse_b is None):
        raise ValueError("out_b and lse_b must be set together.")

    total_q, num_heads, head_dim = out_a.shape
    out = torch.empty(out_a.shape, dtype=dtype, device=out_a.device)
    lse = torch.empty(lse_a.shape, dtype=torch.float32, device=lse_a.device)
    if out.numel() == 0:
        return out, lse
    sink_expanded = sink.expand(num_heads, total_q) if sink is not None else None

    def _grid(meta: dict[str, int]) -> tuple[int, ...]:
        return (triton.cdiv(total_q * num_heads, meta["BLOCK_ROWS"]),)

    _merge_kernel[_grid](
        out_a.contiguous(),
        lse_a.contiguous(),
        out_b.contiguous() if out_b is not None else out_a,
        lse_b.contiguous() if lse_b is not None else lse_a,
        sink_expanded if sink_expanded is not None else lse_a,
        out,
        lse,
        total_q,
        num_heads,
        head_dim,
        sink_expanded.stride(0) if sink_expanded is not None else 0,
        sink_expanded.stride(1) if sink_expanded is not None else 0,
        HAS_B=out_b is not None,
        HAS_SINK=sink is not None,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return out, lse


@triton.autotune(
    configs=_CONFIGS,
    key=["BLOCK_D", "HAS_GRAD_LSE", "SUM_QUERIES"],
    prune_configs_by={"early_config_prune": _prune_spilling_configs},
)
@triton.jit
def _sink_gradient_kernel(
    out_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    grad_out_ptr: tl.tensor,
    grad_lse_ptr: tl.tensor,
    sink_ptr: tl.tensor,
    grad_sink_ptr: tl.tensor,
    total_q: int,
    num_heads: int,
    head_dim: int,
    sink_stride_h: int,
    sink_stride_q: int,
    HAS_GRAD_LSE: tl.constexpr,
    SUM_QUERIES: tl.constexpr,
    QUERIES_PER_PROGRAM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Each program takes QUERIES_PER_PROGRAM queries of one head, BLOCK_ROWS at a time.
    program = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < head_dim
    total = tl.zeros([BLOCK_ROWS], dtype=tl.float32)
    for start in range(0, QUERIES_PER_PROGRAM, BLOCK_ROWS):
        query = program.to(tl.int64) * QUERIES_PER_PROGRAM + start + tl.arange(0, BLOCK_ROWS)
        query_mask = query < total_q
        lse_offsets = head * total_q + query

        offsets = (query * num_heads + head)[:, None] * head_dim + cols[None, :]
        mask = query_mask[:, None] & col_mask[None, :]
        out = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        grad = -tl.sum(out * grad_out, axis=1)
        if HAS_GRAD_LSE:
            grad += tl.load(grad_lse_ptr + lse_offsets, mask=query_mask, other=0.0)

        # The sink gets the probability p = exp(sink - lse). It raises lse by p and scales the output by (1 - p).
        lse = tl.load(lse_ptr + lse_offsets, mask=query_mask, other=float("-inf"))
        sink = tl.load(sink_ptr + head * sink_stride_h + query * sink_stride_q, mask=query_mask, other=0.0)
        empty = lse == float("-inf")
        sink_prob = tl.where(empty, 0.0, tl.exp(sink.to(tl.float32) - tl.where(empty, 0.0, lse)))
        if SUM_QUERIES:
            total += sink_prob * grad
        else:
            tl.store(grad_sink_ptr + lse_offsets, sink_prob * grad, mask=query_mask)
    if SUM_QUERIES:
        tl.store(grad_sink_ptr + head * tl.num_programs(0) + program, tl.sum(total))


# The queries of one program. A multiple of every BLOCK_ROWS in the configs.
_QUERIES_PER_PROGRAM = 128


def attention_sink_gradient(
    out: torch.Tensor,
    lse: torch.Tensor,
    grad_out: torch.Tensor,
    grad_lse: torch.Tensor | None,
    sink: torch.Tensor,
) -> torch.Tensor:
    """Computes the gradient of the sink of a merged attention result.

    Args:
        out: The merged output that includes the sink. Shape: ``(total_q, num_heads, head_dim)``.
        lse: The merged log-sum-exp, in ``torch.float32``. Shape: ``(num_heads, total_q)``.
        grad_out: The gradient of ``out``. Shape: ``(total_q, num_heads, head_dim)``.
        grad_lse: The gradient of ``lse``, or ``None`` if nothing reads it. Shape: ``(num_heads, total_q)``.
        sink: The scaled score of the sink. Shape: broadcastable to ``(num_heads, total_q)``.

    Returns:
        The gradient of ``sink``, in its shape and dtype.
    """
    total_q, num_heads, head_dim = out.shape
    sink_expanded = sink.expand(num_heads, total_q)
    if out.numel() == 0:
        return torch.zeros_like(sink)
    # A sink shared by all queries of a head gets the sum over its queries, so each program writes only its sum.
    # Otherwise each query of each head gets its gradient.
    sum_queries = sink_expanded.stride(1) == 0
    num_programs = triton.cdiv(total_q, _QUERIES_PER_PROGRAM)
    grad_sink = torch.empty(num_heads, num_programs if sum_queries else total_q, dtype=torch.float32, device=out.device)

    _sink_gradient_kernel[num_programs, num_heads](
        out.contiguous(),
        lse.contiguous(),
        grad_out.contiguous(),
        grad_lse.contiguous() if grad_lse is not None else lse,
        sink_expanded,
        grad_sink,
        total_q,
        num_heads,
        head_dim,
        sink_expanded.stride(0),
        sink_expanded.stride(1),
        HAS_GRAD_LSE=grad_lse is not None,
        SUM_QUERIES=sum_queries,
        QUERIES_PER_PROGRAM=_QUERIES_PER_PROGRAM,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return grad_sink.sum_to_size(sink.shape).to(sink.dtype)
