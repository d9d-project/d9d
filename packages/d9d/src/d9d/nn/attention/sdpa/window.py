import torch


class AttentionWindow:
    """The keys of its segment that a query sees.

    A query sees the keys at most ``left`` positions before it and at most ``right`` positions after it. ``None``
    leaves a side unbounded, and a negative ``right`` skips the last ``-right`` keys. For example,
    ``AttentionWindow(None, 0)`` is causal attention and ``AttentionWindow(1023, 0)`` a causal window of 1024 keys.
    """

    def __init__(self, left: int | None, right: int | None) -> None:
        """Constructs the ``AttentionWindow`` object.

        Args:
            left: The largest distance to a key before the query, or ``None`` for unbounded.
            right: The largest distance to a key after the query, or ``None`` for unbounded.

        Raises:
            ValueError: If the window is empty: ``-right`` exceeds ``left``.
        """
        if left is not None and right is not None and -right > left:
            raise ValueError(f"The window (left={left}, right={right}) is empty: -right must not exceed left.")
        self._left = left
        self._right = right

    @property
    def left(self) -> int | None:
        """The largest distance to a key before the query, or ``None`` for unbounded."""
        return self._left

    @property
    def right(self) -> int | None:
        """The largest distance to a key after the query, or ``None`` for unbounded."""
        return self._right

    def sees(self, distance: torch.Tensor) -> torch.Tensor:
        """Marks the keys that a query sees.

        Args:
            distance: The position of the query minus the position of the key.

        Returns:
            A boolean tensor of the shape of ``distance``.
        """
        visible = torch.ones_like(distance, dtype=torch.bool)
        if self._left is not None:
            visible &= distance <= self._left
        if self._right is not None:
            visible &= distance >= -self._right
        return visible

    def shifted(self, keys_behind: int) -> "AttentionWindow":
        """Returns the window measured from the position of the key that is ``keys_behind`` behind the query.

        FlashAttention aligns the last query of a segment with its last key, so its kernels take the window shifted
        by the ``keys_behind`` of the key block. The sides of the shifted window can be negative.
        """
        # left + right stays the same, so the shifted window is not empty either.
        return AttentionWindow(
            None if self._left is None else self._left - keys_behind,
            None if self._right is None else self._right + keys_behind,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AttentionWindow):
            return NotImplemented
        return (self._left, self._right) == (other.left, other.right)

    def __hash__(self) -> int:
        return hash((self._left, self._right))

    def __repr__(self) -> str:
        return f"AttentionWindow(left={self._left}, right={self._right})"
