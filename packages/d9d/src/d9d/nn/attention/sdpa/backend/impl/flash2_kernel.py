import dataclasses
from typing import Any

import torch

from ...types import SdpaKeyBlock, SdpaQueries
from .padding import round_up

_ADVICE = "Install FlashAttention 4, or choose the eager backend with sdpa_backend or D9D_BACKEND_AUTO_SDPA."


@dataclasses.dataclass(frozen=True)
class Flash2Call:
    """The arguments of a FlashAttention 2 kernel call for one key block.

    Attributes:
        head_dim: One padded head dimension for the queries, keys and values, a multiple of 8.
        left: The left window side, ``-1`` for unbounded.
        right: The right window side, ``-1`` for unbounded.
    """

    head_dim: int
    left: int
    right: int

    @classmethod
    def build(cls, queries: SdpaQueries[Any, Any], keys: SdpaKeyBlock, backend_name: str) -> "Flash2Call":
        """Checks that the kernel can run a key block and builds the arguments of its call.

        Returns:
            The arguments of the call.

        Raises:
            ValueError: If the inputs are not in ``torch.float16`` or ``torch.bfloat16``, or the kernel cannot run
                the window for these segments.
        """
        if queries.query.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                f"The {backend_name} backend needs torch.float16 or torch.bfloat16 inputs, but the queries are "
                f"{queries.query.dtype}. Choose the eager backend with sdpa_backend or D9D_BACKEND_AUTO_SDPA."
            )

        shifted = keys.window.shifted(keys.keys_behind)
        left, right = shifted.left, shifted.right
        # The kernel reads a negative window side as unbounded. flash_api.cpp also turns a right side of at least
        # max_seqlen_k into an unbounded one, and then an unbounded right side next to a finite left side into
        # max_seqlen_k. The first query of a segment needs a right side of up to max_seqlen_q - 1 to reach the
        # first key, so a smaller replacement drops keys. Without keys, nothing is dropped.
        fits = (left is None or left >= 0) and (right is None or right >= 0)
        if fits and keys.max_seqlen_k > 0 and (right is None or right >= keys.max_seqlen_k):
            fits = queries.max_seqlen_q - 1 <= (keys.max_seqlen_k if right is None else min(right, keys.max_seqlen_k))
        if not fits:
            raise ValueError(
                f"The {backend_name} backend cannot run {keys.window} at keys_behind ({keys.keys_behind}) with "
                f"max_seqlen_q ({queries.max_seqlen_q}) and max_seqlen_k ({keys.max_seqlen_k}). It needs "
                f"-right <= keys_behind <= left, and a window that reaches the first key of every query. {_ADVICE}"
            )

        # The kernel needs no causal flag: flash_api.cpp makes (-1, 0) causal.
        return cls(
            head_dim=round_up(max(queries.query.shape[-1], keys.value.shape[-1]), 8),
            left=-1 if left is None else left,
            right=-1 if right is None else right,
        )


def reject_lse_gradient(grad_lse: torch.Tensor | None, backend_name: str) -> None:
    """Checks that the backward pass gets no gradient of the log-sum-exp, which the kernel cannot take.

    Raises:
        ValueError: If ``grad_lse`` is set.
    """
    if grad_lse is not None:
        raise ValueError(f"The {backend_name} backend cannot take the gradient of the log-sum-exp. {_ADVICE}")


def lse_from_flash2(lse: torch.Tensor) -> torch.Tensor:
    """Converts the log-sum-exp of the kernel to the convention of d9d.

    Returns:
        The log-sum-exp with ``-inf``, not ``+inf``, for a query that sees no key.
    """
    return lse.masked_fill(lse == float("inf"), float("-inf"))


def lse_to_flash2(lse: torch.Tensor) -> torch.Tensor:
    """Converts a log-sum-exp to the convention of the kernel.

    Returns:
        The log-sum-exp with ``+inf`` for a query that sees no key, so that its probabilities are
        ``exp(-inf - inf) = 0``, not NaN.
    """
    return lse.masked_fill(lse == float("-inf"), float("inf")).contiguous()
