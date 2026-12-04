import dataclasses

import torch

# The public autograd functions of FA4 save their own output for the backward pass. Only the internal functions
# take the merged output and log-sum-exp, so d9d pins the exact version of flash-attn-4.
# ruff: ignore[import-private-name] - only the internal functions take a merged result in the backward pass
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

from ..config import FlashAttention4SdpaBackendConfig, SdpaParameters
from ..protocol import SdpaBackend
from ..types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..window import flash_window_size, validate_window_size
from .kernel_inputs import kernel_head_dim, pad_head_dim, reject_extra_inputs, unpad_head_dim

# The backward preprocess kernel of FA4 needs a head dimension that is a multiple of 32. Other head dimensions hit
# a CuTe predicate-shape bug.
_HEAD_DIM_MULTIPLE = 32


def _last_tokens(cu_seqlens: torch.Tensor, total: int, count: int) -> torch.Tensor:
    # Marks the last `count` tokens of every segment. Shape: (total,).
    tokens = torch.arange(total, device=cu_seqlens.device)
    ends = cu_seqlens[1:].long()
    return tokens >= ends[torch.bucketize(tokens, ends, right=True)] - count


def _used_lengths(cu_seqlens: torch.Tensor, count: int) -> torch.Tensor:
    # The length of every segment without its last `count` tokens. Shape: (num_segments,).
    return (cu_seqlens[1:] - cu_seqlens[:-1] - count).clamp(min=0).to(torch.int32)


@dataclasses.dataclass(frozen=True)
class _KernelMask:
    """The mask arguments of an FA4 call for one key block.

    FA4 reads a negative window side as unbounded. A negative right side means that the last keys of every segment
    are invisible, and a negative left side that the last queries see nothing. The kernel skips them with
    ``seqused_k`` or ``seqused_q``, which also moves the last key or query it aligns the window to.

    Attributes:
        window_size: The window of the kernel, without negative sides.
        seqused_q: The queries of every segment that the kernel computes, or ``None`` for all.
        seqused_k: The keys of every segment that the kernel reads, or ``None`` for all.
        skipped_q: The queries that the kernel does not write, or ``None``. Shape: ``(total_q,)``.
        skipped_k: The keys that the kernel does not write gradients for, or ``None``. Shape: ``(total_k,)``.
    """

    window_size: tuple[int | None, int | None]
    seqused_q: torch.Tensor | None = None
    seqused_k: torch.Tensor | None = None
    skipped_q: torch.Tensor | None = None
    skipped_k: torch.Tensor | None = None

    @classmethod
    def build(cls, queries: SdpaQueries, keys: SdpaKeyBlock) -> "_KernelMask":
        left, right = flash_window_size(keys.window_size, keys.end_distance)
        # A window that is not empty has left + right >= 0, so at most one side is negative.
        if right is not None and right < 0:
            return cls(
                window_size=(None if left is None else left + right, 0),
                seqused_k=_used_lengths(keys.cu_seqlens_k, -right),
                skipped_k=_last_tokens(keys.cu_seqlens_k, keys.key.shape[0], -right),
            )
        if left is not None and left < 0:
            return cls(
                window_size=(0, None if right is None else left + right),
                seqused_q=_used_lengths(queries.cu_seqlens_q, -left),
                skipped_q=_last_tokens(queries.cu_seqlens_q, queries.query.shape[0], -left),
            )
        return cls(window_size=(left, right))


class FlashAttention4Sdpa(SdpaBackend):
    """Scaled dot-product attention that uses FlashAttention 4.

    The backend serves every window and the gradient of the log-sum-exp.
    """

    def __init__(self, config: FlashAttention4SdpaBackendConfig, params: SdpaParameters) -> None:
        """Constructs the ``FlashAttention4Sdpa`` object.

        Args:
            config: Backend configuration.
            params: Structural layer parameters.

        Raises:
            ValueError: If a window of ``params`` is empty.
        """
        for window_size in params.window_sizes:
            validate_window_size(window_size)

    def forward(self, queries: SdpaQueries, keys: SdpaKeyBlock) -> SdpaOutput:
        reject_extra_inputs(queries, "FlashAttention 4")
        validate_window_size(keys.window_size)

        head_dim = kernel_head_dim(queries, keys, _HEAD_DIM_MULTIPLE)
        mask = _KernelMask.build(queries, keys)
        out, lse, *_ = _flash_attn_fwd(
            pad_head_dim(queries.query, head_dim),
            pad_head_dim(keys.key, head_dim),
            pad_head_dim(keys.value, head_dim),
            cu_seqlens_q=queries.cu_seqlens_q,
            cu_seqlens_k=keys.cu_seqlens_k,
            seqused_q=mask.seqused_q,
            seqused_k=mask.seqused_k,
            max_seqlen_q=queries.max_seqlen_q,
            max_seqlen_k=keys.max_seqlen_k,
            softmax_scale=queries.scale,
            window_size_left=mask.window_size[0],
            window_size_right=mask.window_size[1],
            return_lse=True,
        )
        out = unpad_head_dim(out, keys.value.shape[-1])
        # A query that sees no key gets lse = -inf from FA4. The kernel leaves the skipped queries unwritten.
        if mask.skipped_q is not None:
            out = out.masked_fill(mask.skipped_q[:, None, None], 0.0)
            lse = lse.masked_fill(mask.skipped_q[None, :], float("-inf"))
        return SdpaOutput(out=out, lse=lse)

    def backward(
        self,
        queries: SdpaQueries,
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients:
        reject_extra_inputs(queries, "FlashAttention 4")
        validate_window_size(keys.window_size)

        head_dim = kernel_head_dim(queries, keys, _HEAD_DIM_MULTIPLE)
        mask = _KernelMask.build(queries, keys)
        dtype = queries.query.dtype
        # The kernel reads lse = -inf as 0. This is safe: such a query sees no key of this block, so the mask
        # zeroes its probabilities.
        grad_query, grad_key, grad_value = _flash_attn_bwd(
            pad_head_dim(queries.query, head_dim),
            pad_head_dim(keys.key, head_dim),
            pad_head_dim(keys.value, head_dim),
            out=pad_head_dim(merged.out.to(dtype), head_dim),
            dout=pad_head_dim(grad_out.to(dtype), head_dim),
            lse=merged.lse,
            softmax_scale=queries.scale,
            window_size_left=mask.window_size[0],
            window_size_right=mask.window_size[1],
            cu_seqlens_q=queries.cu_seqlens_q,
            cu_seqlens_k=keys.cu_seqlens_k,
            seqused_q=mask.seqused_q,
            seqused_k=mask.seqused_k,
            max_seqlen_q=queries.max_seqlen_q,
            max_seqlen_k=keys.max_seqlen_k,
            dlse=grad_lse,
        )
        grad_query = grad_query[..., : queries.query.shape[-1]]
        grad_key = grad_key[..., : keys.key.shape[-1]]
        grad_value = grad_value[..., : keys.value.shape[-1]]
        # The kernel allocates the gradients without zeroing them and leaves the skipped tokens unwritten.
        if mask.skipped_q is not None:
            grad_query = grad_query.masked_fill(mask.skipped_q[:, None, None], 0.0)
        if mask.skipped_k is not None:
            grad_key = grad_key.masked_fill(mask.skipped_k[:, None, None], 0.0)
            grad_value = grad_value.masked_fill(mask.skipped_k[:, None, None], 0.0)
        return SdpaGradients(query=grad_query, key=grad_key, value=grad_value)
