import dataclasses
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from enum import StrEnum

from torch import nn

from ..bucket import AnyReduction
from .bound import BoundGroup, BoundModule


class BackwardKind(StrEnum):
    """The kind of a backward pass of a module.

    Attributes:
        inputs: A pass that writes no weight gradients, e.g. the input pass of a split backward pass. It reduces
            nothing.
        intermediate: A pass that writes weight gradients and is not the last one of the step.
        final: The last pass of the step that writes weight gradients. It also sums the gradients across replicas.
    """

    inputs = "inputs"
    intermediate = "intermediate"
    final = "final"


@dataclasses.dataclass(frozen=True, slots=True)
class Region:
    """One region of the recorded order and the gradient work around it in a backward pass.

    Attributes:
        group: The group of the region, or ``None`` for a region without a group.
        prepare: The reductions that prepare their gradients before the region.
        reduce: The reductions that run after the region.
    """

    group: BoundGroup | None
    prepare: tuple[AnyReduction, ...]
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
                prepare=tuple(reduction for reduction in reductions if last[reduction] == position),
                # The first region in forward order ends the backward pass of the bucket.
                reduce=tuple(reduction for reduction in reductions if first[reduction] == position),
            )
        )
    return tuple(regions)


class ForwardPass:
    """One forward pass of a module, region by region.

    The first forward pass after ``bind()`` records the order of its regions. A later pass must follow that order, and
    it prefetches the weights of the next region.
    """

    def __init__(self, bound: BoundModule, recorded: tuple[BoundGroup | None, ...] | None):
        """Constructs the ``ForwardPass`` object.

        Args:
            bound: The bound module.
            recorded: The group of each region of the recorded order, or ``None`` on the first pass.
        """
        self._bound = bound
        self._recorded = recorded
        self._order: list[BoundGroup | None] = []

    @property
    def order(self) -> tuple[BoundGroup | None, ...]:
        """The group of each region that the pass entered."""
        return tuple(self._order)

    @contextmanager
    def region(self, root: nn.Module | None) -> Generator[None, None, None]:
        """Puts the unsharded weights of a group into its modules for the next region of the forward pass.

        Args:
            root: The root of the group of the region, or ``None`` for a region without a group.

        Raises:
            ValueError: If the bound parameters are closed, if ``root`` is not the root of a group, or if the region
                differs from the recorded order.
        """
        self._bound.require_open()
        group = None if root is None else self._bound.group(root)
        index = len(self._order)
        next_group = None
        if self._recorded is not None:
            if index >= len(self._recorded) or self._recorded[index] is not group:
                raise ValueError(
                    f"The forward pass of the module ({self._bound.name}) enters the group "
                    f"({self._bound.describe([group])[0]}) at the region ({index}), but the recorded order is "
                    f"({self._bound.describe(self._recorded)}). Use the same order for every microbatch and rank."
                )
            next_group = self._recorded[index + 1] if index + 1 < len(self._recorded) else None
        self._order.append(group)
        with nullcontext() if group is None else self._bound.weights(group, next_group):
            yield


class BackwardPass:
    """One backward pass of a module, region by region in reverse order of the forward pass."""

    def __init__(self, bound: BoundModule, regions: tuple[Region, ...], kind: BackwardKind):
        """Constructs the ``BackwardPass`` object.

        Args:
            bound: The bound module.
            regions: The regions of the recorded order.
            kind: The kind of the pass.
        """
        self._bound = bound
        self._regions = regions
        self._kind = kind
        # The regions run in reverse order, each once: a skipped region would leave a gradient buffer without memory,
        # and a region out of order would reduce gradients that are not complete yet.
        self._next_index = len(regions) - 1
        self._failed = False

    @contextmanager
    def region(self) -> Generator[None, None, None]:
        """Runs the next region in reverse order with its weights, and reduces the complete gradients after it.

        Raises:
            ValueError: If the bound parameters are closed, if a region of this pass raised, if the previous pass did
                not run all its regions, if the pass already ran all its regions, if the final pass of the step already
                reduced a bucket of the region, if a gradient buffer of the region belongs to another stream than the
                current one, or if autograd replaced a gradient instead of accumulating it.
        """
        self._bound.require_open()
        if self._failed:
            raise ValueError(
                f"A region of this backward pass of the module ({self._bound.name}) raised. Call zero_grad() and "
                "start a new pass with backward()."
            )
        if self._next_index < 0:
            raise ValueError(
                f"The backward pass of the module ({self._bound.name}) already ran all its regions. Start the next "
                "pass with backward()."
            )
        index = self._next_index
        region = self._regions[index]
        next_group = self._regions[index - 1].group if index > 0 else None
        writes = self._kind is not BackwardKind.inputs
        if writes:
            if index == len(self._regions) - 1:
                self._bound.begin_backward()
            for reduction in region.prepare:
                reduction.prepare()
        try:
            with nullcontext() if region.group is None else self._bound.weights(region.group, next_group):
                yield
        except BaseException:
            # A failed region leaves partial gradients, which no reduction may read.
            self._failed = True
            raise
        self._next_index -= 1
        if not writes:
            return
        for reduction in region.reduce:
            reduction.reduce(self._kind is BackwardKind.final)
        if self._next_index < 0:
            self._bound.end_backward()
