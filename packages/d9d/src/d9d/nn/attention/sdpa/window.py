import dataclasses

import torch


@dataclasses.dataclass(frozen=True)
class AttentionWindow:
    """The keys of its segment that a query sees.

    The visible keys are one contiguous range of positions: from ``left`` positions before the query to ``right``
    positions after it. ``None`` leaves a side unbounded. A negative side puts that end of the range on the other side
    of the query, so the query skips the keys closest to it.

    Examples:
        ``AttentionWindow(None, 0)``: Causal attention: the query and all keys before it.

        ``AttentionWindow(None, None)``: Bidirectional attention: all keys of the segment.

        ``AttentionWindow(1023, 0)``: A causal window of 1024 keys: the query and the 1023 keys before it.

        ``AttentionWindow(2, 2)``: A local bidirectional window: the query and 2 keys on each side of it.

        ``AttentionWindow(None, 2)``: Causal attention that also sees the next 2 keys.

        ``AttentionWindow(None, -1024)``: The keys at least 1024 positions before the query. Together with
        ``AttentionWindow(1023, 0)`` in another key block, it gives causal attention.

        ``AttentionWindow(-3, None)``: The keys at least 3 positions after the query.

    Keys that are not one range, e.g. near and far keys with different kernels, take one key block per range.

    Creating an ``AttentionWindow`` raises a ``ValueError`` if the window is empty: ``-right`` exceeds ``left``.

    Attributes:
        left: The largest distance to a key before the query, or ``None`` for unbounded.
        right: The largest distance to a key after the query, or ``None`` for unbounded.
    """

    left: int | None
    right: int | None

    def __post_init__(self):
        if self.left is not None and self.right is not None and -self.right > self.left:
            raise ValueError(f"{self} is empty: -right must not exceed left.")

    def sees(self, distance: torch.Tensor) -> torch.Tensor:
        """Marks the keys that a query sees.

        Args:
            distance: The position of the query minus the position of the key.

        Returns:
            A boolean tensor of the shape of ``distance``.
        """
        visible = torch.ones_like(distance, dtype=torch.bool)
        if self.left is not None:
            visible &= distance <= self.left
        if self.right is not None:
            visible &= distance >= -self.right
        return visible

    def shifted(self, keys_behind: int) -> "AttentionWindow":
        """Returns the window measured from the position of the key that is ``keys_behind`` behind the query.

        FlashAttention aligns the last query of a segment with its last key, so its kernels take the window shifted
        by the ``keys_behind`` of the key block. The sides of the shifted window can be negative.
        """
        # left + right stays the same, so the shifted window is not empty either.
        return AttentionWindow(
            None if self.left is None else self.left - keys_behind,
            None if self.right is None else self.right + keys_behind,
        )
