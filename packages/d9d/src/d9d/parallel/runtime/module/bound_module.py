import dataclasses
from collections.abc import Sequence

from torch import nn

from ..bucket import Reduction, SideStreams
from .gradients import SharedGradients
from .group import BoundGroup, module_path
from .weights import SharedWeights


@dataclasses.dataclass(frozen=True, slots=True)
class RegionPlan:
    """One region of the recorded order and the gradient work around it in a backward pass.

    Attributes:
        group: The group of the region, or ``None`` for a region without a group.
        to_prepare: The reductions that a backward pass opens before the region.
        to_reduce: The reductions that a backward pass closes after the region.
    """

    group: BoundGroup | None
    to_prepare: tuple[Reduction, ...]
    to_reduce: tuple[Reduction, ...]


def build_regions(order: Sequence[BoundGroup | None]) -> tuple[RegionPlan, ...]:
    """Builds the gradient work of the backward passes for a recorded order.

    Args:
        order: The group of each region of the forward pass, or ``None`` for a region without a group.

    Returns:
        The regions, in the order of the forward pass.
    """
    first: dict[Reduction, int] = {}
    last: dict[Reduction, int] = {}
    for position, group in enumerate(order):
        for reduction in () if group is None else group.reductions:
            first.setdefault(reduction, position)
            last[reduction] = position

    regions = []
    for position, group in enumerate(order):
        reductions = () if group is None else group.reductions
        regions.append(
            RegionPlan(
                group=group,
                # A tied bucket gets gradients in several regions, from its last one in forward order on.
                to_prepare=tuple(reduction for reduction in reductions if last[reduction] == position),
                # The first region in forward order ends the backward pass of the bucket.
                to_reduce=tuple(reduction for reduction in reductions if first[reduction] == position),
            )
        )
    return tuple(regions)


class BoundModule:
    """One registered module while bound: its groups, its recorded order, and the weights and gradients of its passes.

    Several passes of the module can run at the same time, e.g. two microbatches or a forward and a backward pass. They
    share the weights and the gradients.
    """

    def __init__(
        self,
        name: str,
        module: nn.Module,
        groups: Sequence[BoundGroup],
        streams: SideStreams,
    ):
        """Constructs the ``BoundModule`` object.

        Args:
            name: The name of the module in errors.
            module: The registered module.
            groups: The groups of the module, the group of the module first. Every parameter is in a group.
            streams: The side streams of the runtime.
        """
        self._name = name
        self._module = module
        self._groups = {group.root: group for group in groups}
        # Each item once, though a tied parameter or a shared bucket is in several groups.
        self._handles = tuple(dict.fromkeys(handle for group in groups for handle in group.handles))
        reductions = tuple(dict.fromkeys(reduction for group in groups for reduction in group.reductions))
        self._weights = SharedWeights(name, groups)
        self._gradients = SharedGradients(name, reductions, streams.pending)
        self._closed = False
        # The regions of the order that the first forward pass recorded.
        self._regions: tuple[RegionPlan, ...] | None = None

    @property
    def name(self) -> str:
        """The name of the registered module in errors."""
        return self._name

    @property
    def weights(self) -> SharedWeights:
        """The weights that the passes of the module share."""
        return self._weights

    @property
    def gradients(self) -> SharedGradients:
        """The gradients that the backward passes of the module share."""
        return self._gradients

    @property
    def regions(self) -> tuple[RegionPlan, ...] | None:
        """The regions of the recorded order, or ``None`` before the first forward pass records it."""
        return self._regions

    def record(self, order: Sequence[BoundGroup | None]):
        """Records the order of the regions of the first forward pass.

        Args:
            order: The group of each region, or ``None`` for a region without a group.

        Raises:
            ValueError: If the order omits the group of a parameter.
        """
        used = {handle for group in order if group is not None for handle in group.handles}
        omitted = [handle.plan.name for handle in self._handles if handle not in used]
        if omitted:
            raise ValueError(
                f"The forward pass of the module ({self.name}) omitted the parameters ({omitted}). Enter the group of "
                "every parameter on every forward pass."
            )
        self._regions = build_regions(order)

    def describe(self, order: Sequence[BoundGroup | None]) -> list[str | None]:
        """Returns the names of the groups of an order in errors.

        Args:
            order: The group of each region, or ``None`` for a region without a group.

        Returns:
            The name of each group, with the name of the registered module for its own group.
        """
        return [None if group is None else group.name or self.name for group in order]

    def require_open(self):
        """Checks that the module is still bound.

        Raises:
            ValueError: If ``close()`` ran.
        """
        if self._closed:
            raise ValueError(
                f"The parameters of the module ({self.name}) belong to a closed bind. Call parameters() on the "
                "BoundParameters of a new bind()."
            )

    def group(self, root: nn.Module) -> BoundGroup:
        """Returns the group of a root.

        Args:
            root: The root of the group.

        Returns:
            The group.

        Raises:
            ValueError: If ``root`` is not the root of a group.
        """
        group = self._groups.get(root)
        if group is not None:
            return group
        raise ValueError(
            f"The module ({module_path(self._module, root)}) is not the root of a parameter group of the module "
            f"({self.name}). Pass it in the group roots of register()."
        )

    def unreduced_groups(self) -> list[str]:
        """Returns the names of the groups that no final backward pass of the step reduced.

        Returns:
            The names of the groups.
        """
        return [
            group.name or self.name
            for group in self._groups.values()
            if any(not reduction.gradients.reduced for reduction in group.reductions)
        ]

    def zero_grad(self):
        """Zeroes the gradients, also the partial ones of a failed backward pass, and ends every pass.

        Raises:
            ValueError: If a region is open.
        """
        self._weights.end_all()
        self._gradients.zero_grad()

    def close(self):
        """Frees the buffers and the unsharded parameters, and sets the gradients of the sharded parameters to ``None``.

        Afterwards, ``require_open()`` raises.
        """
        self._gradients.close()
        self._weights.close()
        self._closed = True
