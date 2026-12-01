from collections.abc import Generator, Sequence
from contextlib import contextmanager

from torch import nn

from ..bucket import (
    AnyReduction,
    BucketGradients,
    ParameterHandle,
    ReplicatedReduction,
    ShardedReduction,
    SideStreams,
    WeightGather,
    make_local_handle,
)
from ..plan import BucketPlan, GroupName, ModulePlan, ParameterName
from .groups import BoundGroup, ParameterGroups
from .regions import BackwardPass, Region, plan_regions


class ModuleParameters:
    """The parameters of one registered module: the weights of its groups, its region order and its backward passes."""

    def __init__(self, groups: ParameterGroups):
        """Constructs the ``ModuleParameters`` object.

        Args:
            groups: The parameter groups of the module.
        """
        self._groups = groups
        self._regions: tuple[Region, ...] | None = None

    @property
    def order(self) -> tuple[nn.Module | None, ...] | None:
        """The root of the group of each region of the recorded order, or ``None`` before ``record_order()``."""
        if self._regions is None:
            return None
        return tuple(None if region.group is None else region.group.root for region in self._regions)

    def _names(self, order: Sequence[BoundGroup | None]) -> list[str | None]:
        return [None if group is None else self._groups.display_name(group) for group in order]

    def record_order(self, order: Sequence[nn.Module | None]):
        """Records the order of the first forward pass, or checks a later one against it.

        Args:
            order: The root of the group of each region of the forward pass, or ``None`` for a region without a
                group.

        Raises:
            ValueError: If the bound parameters are closed, if a module is not the root of a group, if the order
                differs from the recorded one, or if it omits parameters.
        """
        self._groups.require_open()
        groups = tuple(None if root is None else self._groups.group(root) for root in order)
        if self._regions is not None:
            recorded = tuple(region.group for region in self._regions)
            if _group_names(recorded) != _group_names(groups):
                raise ValueError(
                    f"The parameter group order ({self._names(groups)}) of the module ({self._groups.name}) differs "
                    f"from the recorded order ({self._names(recorded)}). Use the same order for every microbatch and "
                    "rank."
                )
            return
        omitted = self._groups.omitted(groups)
        if omitted:
            raise ValueError(
                f"The forward pass of the module ({self._groups.name}) omitted the parameters ({omitted}). Enter the "
                "group of every parameter on every forward pass."
            )
        self._regions = plan_regions(groups)

    @contextmanager
    def group_weights(self, root: nn.Module, next_root: nn.Module | None) -> Generator[None, None, None]:
        """Puts the unsharded weights of a group into its modules for a region of the forward pass.

        It gathers the weights unless a previous region prefetched or kept them, and starts the gather of the group of
        ``next_root``. On exit, it frees the weights that this group does not use.

        Args:
            root: The root of the group.
            next_root: The root of the group of the next region, or ``None``.

        Raises:
            ValueError: If the bound parameters are closed, or if a module is not the root of a group.
        """
        self._groups.require_open()
        group = self._groups.group(root)
        next_group = None if next_root is None else self._groups.group(next_root)
        with self._groups.weights(group, next_group):
            yield

    def backward(self, final: bool | None) -> BackwardPass:
        """Starts a backward pass over the recorded order.

        Args:
            final: Whether this is the final backward pass of the step, or ``None`` for a pass that writes no weight
                gradients, such as the input pass of a split backward pass.

        Returns:
            The backward pass.

        Raises:
            ValueError: If the bound parameters are closed, or if no order is recorded.
        """
        self._groups.require_open()
        if self._regions is None:
            raise ValueError(
                f"The module ({self._groups.name}) has no recorded order. Call record_order() after the first forward "
                "pass."
            )
        return BackwardPass(self._groups, self._regions, final)


class BoundModule:
    """The buffers, the hooks and the unsharded parameters of one registered module while it is bound."""

    def __init__(self, groups: ParameterGroups):
        """Constructs the ``BoundModule`` object.

        Args:
            groups: The parameter groups of the module, which hold its weight gathers and gradient reductions.
        """
        self._groups = groups
        self._parameters = ModuleParameters(groups)

    @property
    def parameters(self) -> ModuleParameters:
        """The parameters of the module for its caller."""
        return self._parameters

    def _reductions(self) -> list[AnyReduction]:
        # A bucket of a tied parameter or without a gather is in several groups.
        return list(dict.fromkeys(reduction for group in self._groups.groups for reduction in group.reductions))

    def _gathers(self) -> list[WeightGather]:
        return list(dict.fromkeys(gather for group in self._groups.groups for gather in group.gathers))

    @property
    def gradients(self) -> list[BucketGradients]:
        """The gradients of the trainable buckets."""
        return [reduction.gradients for reduction in self._reductions()]

    def unreduced_groups(self) -> list[str]:
        """Returns the names of the groups that no final backward pass of the step reduced.

        Returns:
            The names of the groups.
        """
        return [
            self._groups.display_name(group)
            for group in self._groups.groups
            if any(not reduction.gradients.reduced for reduction in group.reductions)
        ]

    def zero_grad(self):
        """Zeroes the gradients."""
        for reduction in self._reductions():
            reduction.zero_grad()

    def invalidate_weights(self):
        """Drops the unsharded weights, so the next region gathers the sharded weights again."""
        for gather in self._gathers():
            gather.invalidate()

    def close(self):
        """Frees the buffers and the unsharded parameters, and sets the gradients of the sharded parameters to ``None``.

        Afterwards, the methods of its ``ModuleParameters`` raise.
        """
        self.invalidate_weights()
        for reduction in self._reductions():
            reduction.close()
        self._groups.close()


def bind_module(module: nn.Module, plan: ModulePlan, streams: SideStreams) -> BoundModule:
    """Builds the unsharded parameters, the weight gathers and the gradient reductions of a registered module.

    Args:
        module: The registered module.
        plan: The plan of the module.
        streams: The side streams of the runtime.

    Returns:
        The bound module.
    """
    groups = {
        name: BoundGroup(name=name, root=root, handles=[], gathers=[], reductions=[])
        for name, root in plan.roots.items()
    }
    handles = _bind_weights(plan, groups, streams)
    _bind_reductions(plan, groups, handles, streams)
    for parameter in plan.parameters:
        for name in parameter.groups:
            groups[name].handles.append(handles[parameter.name])
    return BoundModule(ParameterGroups(module, list(groups.values())))


def _bind_weights(
    plan: ModulePlan, groups: dict[GroupName, BoundGroup], streams: SideStreams
) -> dict[ParameterName, ParameterHandle]:
    # A parameter without a gather views its local data. The unsharded parameters of a gathered bucket view its
    # weight buffer, so its gather creates them.
    gathered = {x.name for bucket in plan.buckets if bucket.gather_group is not None for x in bucket.parameters}
    handles = {x.name: make_local_handle(x) for x in plan.parameters if x.name not in gathered}
    for bucket in plan.buckets:
        if bucket.gather_group is not None:
            gather = WeightGather(bucket, bucket.gather_group, streams.gather)
            handles.update((handle.plan.name, handle) for handle in gather.handles)
            for name in bucket.groups:
                groups[name].gathers.append(gather)
    return handles


def _bind_reductions(
    plan: ModulePlan,
    groups: dict[GroupName, BoundGroup],
    handles: dict[ParameterName, ParameterHandle],
    streams: SideStreams,
):
    built: list[tuple[BucketPlan, AnyReduction]] = []
    try:
        for bucket in plan.buckets:
            reduction = _new_reduction(bucket, [handles[x.name] for x in bucket.parameters], streams)
            if reduction is not None:
                built.append((bucket, reduction))
    except Exception:
        # The gradients of the sharded parameters would keep the gradient memory of the built reductions.
        for _, reduction in built:
            reduction.close()
        raise
    for bucket, reduction in built:
        for name in bucket.groups:
            groups[name].reductions.append(reduction)


def _group_names(order: Sequence[BoundGroup | None]) -> tuple[GroupName | None, ...]:
    return tuple(None if group is None else group.name for group in order)


def _new_reduction(bucket: BucketPlan, handles: list[ParameterHandle], streams: SideStreams) -> AnyReduction | None:
    match bucket.gather_group:
        case None:
            # The plan has a bucket without a gather only for trainable parameters.
            return ReplicatedReduction(bucket, handles, streams.reduce)
        case gather_group if bucket.trainable:
            return ShardedReduction(bucket, gather_group, handles, streams.reduce, streams.pending)
        case _:
            return None
