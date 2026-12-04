import dataclasses
from collections.abc import Sequence

WindowSize = tuple[int | None, int | None]


def validate_window_size(window_size: WindowSize) -> None:
    """Checks that a window is not empty.

    Raises:
        ValueError: If ``-right`` exceeds ``left``.
    """
    left, right = window_size
    if left is not None and right is not None and -right > left:
        raise ValueError(f"The window window_size ({window_size}) is empty. -right must not exceed left.")


def flash_window_size(window_size: WindowSize, end_distance: int) -> WindowSize:
    """Converts a window to the window of a FlashAttention kernel.

    FlashAttention aligns the last query of a segment with its last key, so it measures distances from
    ``end_distance``.

    Returns:
        The window of the kernel. Its sides can be negative.
    """
    left, right = window_size
    return (
        None if left is None else left - end_distance,
        None if right is None else right + end_distance,
    )


@dataclasses.dataclass(frozen=True)
class Flash2WindowArgs:
    """The mask arguments of a FlashAttention 2 kernel.

    Attributes:
        causal: Whether the kernel applies a causal mask.
        left: The left window side, ``-1`` for unbounded.
        right: The right window side, ``-1`` for unbounded.
    """

    causal: bool
    left: int
    right: int


def flash2_window_args(
    window_size: WindowSize, end_distance: int, max_seqlen_q: int, max_seqlen_k: int
) -> Flash2WindowArgs | None:
    """Converts a window to the mask arguments of a FlashAttention 2 kernel.

    The kernel reads a negative window side as unbounded, so it runs a window only if
    ``-right <= end_distance <= left``. It also replaces a right side of at least ``max_seqlen_k``, or a missing one
    next to a finite left side, so it runs such a window only if the replacement still reaches the first key of
    every query.

    Returns:
        The mask arguments, or ``None`` if the kernel cannot run the window for these segments.
    """
    left, right = flash_window_size(window_size, end_distance)
    if (left is not None and left < 0) or (right is not None and right < 0):
        return None
    # The causal mask skips the window checks of the kernel.
    if left is None and right == 0:
        return Flash2WindowArgs(causal=True, left=-1, right=-1)
    # flash_api.cpp turns a right side of at least max_seqlen_k into an unbounded one, and then an unbounded right
    # side next to a finite left side into max_seqlen_k. The first query of a segment needs a right side of up to
    # max_seqlen_q - 1 to reach the first key, so a smaller replacement drops keys.
    if right is None or right >= max_seqlen_k:
        reach = max_seqlen_k if right is None else min(right, max_seqlen_k)
        if max_seqlen_q - 1 > reach:
            return None
    return Flash2WindowArgs(
        causal=False,
        left=-1 if left is None else left,
        right=-1 if right is None else right,
    )


def flash2_serves(window_sizes: Sequence[WindowSize], needs_lse_gradient: bool) -> bool:
    """Checks whether a FlashAttention 2 kernel can serve a layer at ``end_distance`` 0.

    The kernel has no input for the gradient of the log-sum-exp.

    Returns:
        Whether the kernel runs every window and the layer needs no gradient of the log-sum-exp.
    """
    # A layer has as many queries as keys in each segment, so the replaced right side always reaches the first key.
    return not needs_lse_gradient and all(
        flash2_window_args(window, 0, max_seqlen_q=1, max_seqlen_k=1) is not None for window in window_sizes
    )
