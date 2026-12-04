import dataclasses
from typing import Any

import torch

# The public autograd functions of FA4 save their own output for the backward pass. Only the internal functions
# take the merged output and log-sum-exp.
# ruff: ignore[import-private-name] - only the internal functions take a merged result in the backward pass
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..protocol import SdpaBackend
from .padding import pad_last_dim, round_up, unpad_last_dim

# The backward preprocess kernel of FA4 needs head dimensions that are a multiple of 32. Other head dimensions hit
# a CuTe predicate-shape bug.
_HEAD_DIM_MULTIPLE = 32


def _skip_last(cu_seqlens: torch.Tensor, total: int, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Skips the last ``count`` tokens of every segment.

    Returns:
        The number of the other tokens of every segment, in ``torch.int32``, and a mask of the skipped tokens.
        Shape: ``(num_segments,)`` and ``(total,)``.
    """
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1] - count).clamp(min=0).to(torch.int32)
    tokens = torch.arange(total, device=cu_seqlens.device)
    ends = cu_seqlens[1:].long()
    return lengths, tokens >= ends[torch.bucketize(tokens, ends, right=True)] - count


@dataclasses.dataclass(frozen=True)
class _KernelCall:
    """The arguments of an FA4 call for one key block.

    FA4 reads a negative window side as unbounded. A negative right side means that the last keys of every segment
    are invisible, and a negative left side that the last queries see nothing. The kernel skips them with
    ``seqused_k`` or ``seqused_q``, which also moves the last key or query it aligns the window to.

    Attributes:
        head_dim: The padded head dimension of the queries and keys.
        v_head_dim: The padded head dimension of the values.
        left: The left window side of the kernel, not negative, or ``None`` for unbounded.
        right: The right window side of the kernel, not negative, or ``None`` for unbounded.
        seqused_q: The queries of every segment that the kernel computes, or ``None`` for all.
        seqused_k: The keys of every segment that the kernel reads, or ``None`` for all.
        skipped_q: The queries that the kernel does not write, or ``None``. Shape: ``(total_q,)``.
        skipped_k: The keys that the kernel does not write gradients for, or ``None``. Shape: ``(total_k,)``.
    """

    head_dim: int
    v_head_dim: int
    left: int | None
    right: int | None
    seqused_q: torch.Tensor | None = None
    seqused_k: torch.Tensor | None = None
    skipped_q: torch.Tensor | None = None
    skipped_k: torch.Tensor | None = None

    @classmethod
    def build(cls, queries: SdpaQueries[Any, Any], keys: SdpaKeyBlock) -> "_KernelCall":
        # FA4 takes different head dimensions for the queries and the values, and on SM100 some pairs only, e.g.
        # (192, 128) of DeepSeek. Padding both to one dimension would give an unsupported pair.
        head_dim = round_up(queries.query.shape[-1], _HEAD_DIM_MULTIPLE)
        v_head_dim = round_up(keys.value.shape[-1], _HEAD_DIM_MULTIPLE)
        shifted = keys.window.shifted(keys.keys_behind)
        left, right = shifted.left, shifted.right
        # A window that is not empty has left + right >= 0, so at most one side is negative.
        if right is not None and right < 0:
            seqused_k, skipped_k = _skip_last(keys.cu_seqlens_k, keys.key.shape[0], -right)
            left = None if left is None else left + right
            return cls(head_dim, v_head_dim, left, 0, seqused_k=seqused_k, skipped_k=skipped_k)
        if left is not None and left < 0:
            seqused_q, skipped_q = _skip_last(queries.cu_seqlens_q, queries.query.shape[0], -left)
            right = None if right is None else left + right
            return cls(head_dim, v_head_dim, 0, right, seqused_q=seqused_q, skipped_q=skipped_q)
        return cls(head_dim, v_head_dim, left, right)


class FlashAttention4Sdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses FlashAttention 4.

    The backend serves every window and the gradient of the log-sum-exp.
    """

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        call = _KernelCall.build(queries, keys)
        out, lse, *_ = _flash_attn_fwd(
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.v_head_dim),
            cu_seqlens_q=queries.cu_seqlens_q,
            cu_seqlens_k=keys.cu_seqlens_k,
            seqused_q=call.seqused_q,
            seqused_k=call.seqused_k,
            max_seqlen_q=queries.max_seqlen_q,
            max_seqlen_k=keys.max_seqlen_k,
            softmax_scale=queries.scale,
            window_size_left=call.left,
            window_size_right=call.right,
            return_lse=True,
        )
        out = unpad_last_dim(out, keys.value.shape[-1])
        # A query that sees no key gets lse = -inf from FA4. The kernel leaves the skipped queries unwritten.
        if call.skipped_q is not None:
            out = out.masked_fill(call.skipped_q[:, None, None], 0.0)
            lse = lse.masked_fill(call.skipped_q[None, :], float("-inf"))
        return SdpaOutput(out=out, lse=lse)

    def backward(
        self,
        queries: SdpaQueries[None, None],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[None, None]:
        call = _KernelCall.build(queries, keys)
        dtype = queries.query.dtype
        # The kernel reads lse = -inf as 0. This is safe: such a query sees no key of this block, so the mask
        # zeroes its probabilities.
        grad_query, grad_key, grad_value = _flash_attn_bwd(
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.v_head_dim),
            out=pad_last_dim(merged.out.to(dtype), call.v_head_dim),
            dout=pad_last_dim(grad_out.to(dtype), call.v_head_dim),
            lse=merged.lse,
            softmax_scale=queries.scale,
            window_size_left=call.left,
            window_size_right=call.right,
            cu_seqlens_q=queries.cu_seqlens_q,
            cu_seqlens_k=keys.cu_seqlens_k,
            seqused_q=call.seqused_q,
            seqused_k=call.seqused_k,
            max_seqlen_q=queries.max_seqlen_q,
            max_seqlen_k=keys.max_seqlen_k,
            dlse=grad_lse,
        )
        grad_query = grad_query[..., : queries.query.shape[-1]]
        grad_key = grad_key[..., : keys.key.shape[-1]]
        grad_value = grad_value[..., : keys.value.shape[-1]]
        # The kernel allocates the gradients without zeroing them and leaves the skipped tokens unwritten.
        if call.skipped_q is not None:
            grad_query = grad_query.masked_fill(call.skipped_q[:, None, None], 0.0)
        if call.skipped_k is not None:
            grad_key = grad_key.masked_fill(call.skipped_k[:, None, None], 0.0)
            grad_value = grad_value.masked_fill(call.skipped_k[:, None, None], 0.0)
        return SdpaGradients(query=grad_query, key=grad_key, value=grad_value, query_inputs=None, common_inputs=None)
