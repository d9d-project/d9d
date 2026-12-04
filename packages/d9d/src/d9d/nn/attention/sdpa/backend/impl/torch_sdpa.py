import dataclasses
from typing import Any

import torch

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..protocol import SdpaBackend
from .padding import pad_last_dim, round_up, unpad_last_dim

_ADVICE = "Install FlashAttention 4, or choose the eager backend with sdpa_backend or D9D_BACKEND_AUTO_SDPA."


@dataclasses.dataclass(frozen=True)
class _KernelCall:
    """The arguments of a kernel call for one key block.

    Attributes:
        head_dim: One padded head dimension for the queries, keys and values, a multiple of 8.
        left: The left window side, ``-1`` for unbounded.
        right: The right window side, ``-1`` for unbounded.
    """

    head_dim: int
    left: int
    right: int

    @classmethod
    def build(cls, queries: SdpaQueries[Any, Any], keys: SdpaKeyBlock) -> "_KernelCall":
        """Checks that the kernel can run a key block and builds the arguments of its call.

        Returns:
            The arguments of the call.

        Raises:
            ValueError: If the inputs are not in ``torch.float16`` or ``torch.bfloat16``, or the kernel cannot run
                the window for these segments.
        """
        if queries.query.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                f"The PyTorch backend needs torch.float16 or torch.bfloat16 inputs, but the queries are "
                f"{queries.query.dtype}. Choose the eager backend with sdpa_backend or D9D_BACKEND_AUTO_SDPA."
            )

        shifted = keys.window.shifted(keys.keys_behind)
        left, right = shifted.left, shifted.right
        # The kernel reads a negative window side as unbounded. Its flash_api.cpp also turns a right side of at least
        # max_seqlen_k into an unbounded one, and then an unbounded right side next to a finite left side into
        # max_seqlen_k. The first query of a segment needs a right side of up to max_seqlen_q - 1 to reach the
        # first key, so a smaller replacement drops keys. Without keys, nothing is dropped.
        fits = (left is None or left >= 0) and (right is None or right >= 0)
        if fits and keys.max_seqlen_k > 0 and (right is None or right >= keys.max_seqlen_k):
            fits = queries.max_seqlen_q - 1 <= (keys.max_seqlen_k if right is None else min(right, keys.max_seqlen_k))
        if not fits:
            raise ValueError(
                f"The PyTorch backend cannot run {keys.window} at keys_behind ({keys.keys_behind}) with "
                f"max_seqlen_q ({queries.max_seqlen_q}) and max_seqlen_k ({keys.max_seqlen_k}). It needs "
                f"-right <= keys_behind <= left, and a window that reaches the first key of every query. {_ADVICE}"
            )

        # The kernel needs no causal flag: flash_api.cpp makes (-1, 0) causal.
        return cls(
            head_dim=round_up(max(queries.query.shape[-1], keys.value.shape[-1]), 8),
            left=-1 if left is None else left,
            right=-1 if right is None else right,
        )


def _reject_lse_gradient(grad_lse: torch.Tensor | None) -> None:
    """Checks that the backward pass gets no gradient of the log-sum-exp, which the kernel cannot take.

    Raises:
        ValueError: If ``grad_lse`` is set.
    """
    if grad_lse is not None:
        raise ValueError(f"The PyTorch backend cannot take the gradient of the log-sum-exp. {_ADVICE}")


def _lse_from_kernel(lse: torch.Tensor) -> torch.Tensor:
    """Converts the log-sum-exp of the kernel to the convention of d9d.

    Returns:
        The log-sum-exp with ``-inf``, not ``+inf``, for a query that sees no key.
    """
    return lse.masked_fill(lse == float("inf"), float("-inf"))


def _lse_to_kernel(lse: torch.Tensor) -> torch.Tensor:
    """Converts a log-sum-exp to the convention of the kernel.

    Returns:
        The log-sum-exp with ``+inf`` for a query that sees no key, so that its probabilities are
        ``exp(-inf - inf) = 0``, not NaN.
    """
    return lse.masked_fill(lse == float("-inf"), float("inf")).contiguous()


class TorchSdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses the FlashAttention 2 kernel built into PyTorch.

    The kernel needs a GPU of compute capability 8.0 or higher and ``torch.float16`` or ``torch.bfloat16`` inputs.
    It runs a window only if ``-right <= keys_behind <= left`` and takes no gradient of the log-sum-exp.
    """

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        call = _KernelCall.build(queries, keys)
        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.head_dim),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=queries.scale,
            window_size_left=call.left,
            window_size_right=call.right,
        )
        return SdpaOutput(out=unpad_last_dim(out, keys.value.shape[-1]), lse=_lse_from_kernel(lse))

    def backward(
        self,
        queries: SdpaQueries[None, None],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[None, None]:
        _reject_lse_gradient(grad_lse)
        call = _KernelCall.build(queries, keys)
        dtype = queries.query.dtype
        # Without dropout the kernel reads no random state, so the state is zeros, as in varlen_attn().
        rng_state = torch.zeros(2, dtype=torch.uint64, device=queries.query.device)
        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        grad_query, grad_key, grad_value = torch.ops.aten._flash_attention_backward(
            pad_last_dim(grad_out.to(dtype), call.head_dim),
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.head_dim),
            pad_last_dim(merged.out.to(dtype), call.head_dim),
            _lse_to_kernel(merged.lse),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            rng_state=rng_state,
            unused=torch.empty(0, device=queries.query.device),
            scale=queries.scale,
            window_size_left=call.left,
            window_size_right=call.right,
        )
        return SdpaGradients(
            query=grad_query[..., : queries.query.shape[-1]],
            key=grad_key[..., : keys.key.shape[-1]],
            value=grad_value[..., : keys.value.shape[-1]],
            query_inputs=None,
            common_inputs=None,
        )
