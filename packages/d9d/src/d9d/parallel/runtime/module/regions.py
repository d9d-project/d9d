import dataclasses
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext

from ..bucket import AnyReduction, ReplicatedReduction, ShardedReduction
from .groups import BoundGroup, ParameterGroups


@dataclasses.dataclass(frozen=True, slots=True)
class Region:
    """One region of the recorded order and the gradient work around it in a backward pass.

    Attributes:
        group: The group of the region, or ``None`` for a region without a group.
        prepare: The reductions that allocate their gradient buffers before the region.
        reduce: The reductions that run after the region.
    """

    group: BoundGroup | None
    prepare: tuple[ShardedReduction, ...]
    reduce: tuple[AnyReduction, ...]


def plan_regions(order: Sequence[BoundGroup | None]) -> tuple[Region, ...]:
    """Plans the gradient work of the backward passes for a recorded order.

    Args:
        order: The group of each region of the forward pass, or ``None`` for a region without a group.

    Returns:
        The regions, in the order of the forward pass.
    """
    first: dict[AnyReduction, int] = {}
    last: dict[AnyReduction, int] = {}
    for position, group in enumerate(order):
        for reduction in () if group is None else group.reductions:
            first.setdefault(reduction, position)
            last[reduction] = position

    regions = []
    for position, group in enumerate(order):
        reductions = () if group is None else group.reductions
        regions.append(
            Region(
                group=group,
                # A tied bucket gets gradients in several regions, from its last one in forward order on.
                prepare=tuple(reduction for reduction in _sharded(reductions) if last[reduction] == position),
                # The first region in forward order ends the backward pass of the bucket.
                reduce=tuple(reduction for reduction in reductions if first[reduction] == position),
            )
        )
    return tuple(regions)


def _sharded(reductions: Sequence[AnyReduction]) -> list[ShardedReduction]:
    sharded = []
    for reduction in reductions:
        match reduction:
            case ShardedReduction():
                sharded.append(reduction)
            case ReplicatedReduction():
                # Autograd accumulates into the buffer of the bucket over the whole step.
                pass
    return sharded


class BackwardPass:
    """One backward pass of a module, region by region."""

    def __init__(self, groups: ParameterGroups, regions: tuple[Region, ...], final: bool | None):
        """Constructs the ``BackwardPass`` object.

        Args:
            groups: The parameter groups of the module.
            regions: The regions of the recorded order.
            final: Whether this is the final backward pass of the step, or ``None`` for a pass that writes no weight
                gradients.
        """
        self._groups = groups
        self._regions = regions
        self._final = final
        # The regions run in reverse order, each once: a skipped region would leave a gradient buffer without memory,
        # and a region out of order would reduce gradients that are not complete yet.
        self._next_index = len(regions) - 1

    @contextmanager
    def region(self, index: int) -> Generator[None, None, None]:
        """Puts the weights of a region into its modules, and reduces the complete gradients after the region.

        Args:
            index: The position of the region in the forward pass.

        Raises:
            ValueError: If the bound parameters are closed, if the region is not the next one in reverse order, if it
                runs on another stream than ``bind()``, or if autograd replaced a gradient instead of accumulating it.
        """
        self._groups.require_open()
        if index != self._next_index:
            raise ValueError(
                f"The backward pass of the module ({self._groups.name}) expects the region ({self._next_index}), "
                f"not ({index}). Run the regions in reverse order of the forward pass, each once."
            )
        region = self._regions[index]
        next_group = self._regions[index - 1].group if index > 0 else None
        if self._final is not None:
            for reduction in region.prepare:
                reduction.prepare()
        with nullcontext() if region.group is None else self._groups.weights(region.group, next_group):
            # Without try: the reductions run only after a successful region.
            yield
        self._next_index -= 1
        if self._final is None:
            return
        for reduction in region.reduce:
            reduction.reduce(self._final)
