WindowSize = tuple[int | None, int | None]
"""The keys of its segment that a query sees, as ``(left, right)``.

A query sees the keys at most ``left`` positions before it and at most ``right`` positions after it. ``None`` leaves a
side unbounded, and a negative ``right`` skips the last ``-right`` keys, e.g. ``(None, 0)`` is causal attention.
"""


def validate_window_size(window_size: WindowSize) -> None:
    """Checks that a window is not empty.

    Raises:
        ValueError: If ``-right`` exceeds ``left``.
    """
    left, right = window_size
    if left is not None and right is not None and -right > left:
        raise ValueError(f"window_size ({window_size}) is empty: -right must not exceed left.")
