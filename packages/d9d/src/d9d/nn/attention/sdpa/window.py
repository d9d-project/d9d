import dataclasses

import torch


@dataclasses.dataclass(frozen=True)
class AttentionWindow:
    """The keys of its segment that a query sees.

    A query sees the keys at most ``left`` positions before it and at most ``right`` positions after it. ``None``
    leaves a side unbounded, and a negative ``right`` skips the last ``-right`` keys. For example,
    ``AttentionWindow(None, 0)`` is causal attention and ``AttentionWindow(1023, 0)`` a causal window of 1024 keys.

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
