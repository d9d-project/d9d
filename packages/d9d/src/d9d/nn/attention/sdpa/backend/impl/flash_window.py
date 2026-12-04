from collections.abc import Sequence

from ...window import WindowSize


def flash_window_size(window_size: WindowSize, keys_behind: int) -> WindowSize:
    """Converts a window to the window of a FlashAttention kernel.

    FlashAttention aligns the last query of a segment with its last key, so it measures distances from
    ``keys_behind``.

    Returns:
        The window of the kernel. Its sides can be negative.
    """
    left, right = window_size
    return (
        None if left is None else left - keys_behind,
        None if right is None else right + keys_behind,
    )


def flash2_window_fits(window_size: WindowSize, keys_behind: int) -> bool:
    """Checks whether a FlashAttention 2 kernel can run a window at ``keys_behind``.

    The kernel reads a negative window side as unbounded.

    Returns:
        Whether ``-right <= keys_behind <= left``.
    """
    left, right = flash_window_size(window_size, keys_behind)
    return (left is None or left >= 0) and (right is None or right >= 0)


def flash2_window_args(
    window_size: WindowSize, keys_behind: int, max_seqlen_q: int, max_seqlen_k: int
) -> tuple[int, int] | None:
    """Converts a window to the window sides of a FlashAttention 2 kernel.

    The kernel runs a window only if ``flash2_window_fits()``. It also replaces a right side of at least
    ``max_seqlen_k``, or a missing one next to a finite left side, so it runs such a window only if the replacement
    still reaches the first key of every query.

    Returns:
        The left and right sides, ``-1`` for unbounded, or ``None`` if the kernel cannot run the window for these
        segments.
    """
    if not flash2_window_fits(window_size, keys_behind):
        return None
    left, right = flash_window_size(window_size, keys_behind)
    # flash_api.cpp turns a right side of at least max_seqlen_k into an unbounded one, and then an unbounded right
    # side next to a finite left side into max_seqlen_k. The first query of a segment needs a right side of up to
    # max_seqlen_q - 1 to reach the first key, so a smaller replacement drops keys. Without keys, nothing is dropped.
    if max_seqlen_k > 0 and (right is None or right >= max_seqlen_k):
        reach = max_seqlen_k if right is None else min(right, max_seqlen_k)
        if max_seqlen_q - 1 > reach:
            return None
    # The kernel needs no causal flag: flash_api.cpp makes (-1, 0) causal.
    return (-1 if left is None else left, -1 if right is None else right)


def flash2_serves(window_sizes: Sequence[WindowSize], needs_lse_gradient: bool) -> bool:
    """Checks whether a FlashAttention 2 kernel can serve a layer at ``keys_behind`` 0.

    A layer has as many queries as keys in each segment, so only the signs of the window sides matter. The kernel
    has no input for the gradient of the log-sum-exp.

    Returns:
        Whether the kernel runs every window and the layer needs no gradient of the log-sum-exp.
    """
    return not needs_lse_gradient and all(flash2_window_fits(window, 0) for window in window_sizes)
