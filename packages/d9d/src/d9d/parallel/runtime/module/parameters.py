from collections.abc import Generator
from contextlib import contextmanager

from torch import nn

from ..bucket import (
    AnyReduction,
    GatheredReduction,
    LocalReduction,
    ParameterHandle,
    SideStreams,
    WeightGather,
    make_local_handle,
)
from ..plan import AnyBucketPlan, GatheredBucketPlan, GroupName, LocalBucketPlan, ModulePlan, ParameterName
from .bound import BoundGroup, BoundModule
from .regions import BackwardKind, BackwardPass, ForwardPass, Region, plan_regions


class ModuleParameters:
    """The parameters of one registered module: its forward and backward passes over the recorded region order."""

    def __init__(self, bound: BoundModule):
        """Constructs the ``ModuleParameters`` object.

        Args:
            bound: The bound module.
        """
        self._bound = bound
        self._regions: tuple[Region, ...] | None = None

    @contextmanager
    def forward(self) -> Generator[ForwardPass, None, None]:
        """Runs a forward pass of the module, region by region.

        The first pass after ``bind()`` records the order of its regions on exit. A later pass must follow it.

        Yields:
            The forward pass.

        Raises:
            ValueError: If the bound parameters are closed, if the first pass omits parameters, or if a later pass
                differs from the recorded order.
        """
        self._bound.require_open()
        recorded = None if self._regions is None else tuple(region.group for region in self._regions)
        forward = ForwardPass(self._bound, recorded)
        yield forward  # ruff: ignore[fallible-context-manager] - only a successful pass records the order
        order = forward.order
        if recorded is not None:
            if len(order) != len(recorded):
                raise ValueError(
                    f"The forward pass of the module ({self._bound.name}) ran the regions "
                    f"({self._bound.describe(order)}), but the recorded order is ({self._bound.describe(recorded)}). "
                    "Use the same order for every microbatch and rank."
                )
            return
        omitted = self._bound.omitted(order)
        if omitted:
            raise ValueError(
                f"The forward pass of the module ({self._bound.name}) omitted the parameters ({omitted}). Enter the "
                "group of every parameter on every forward pass."
            )
        self._regions = plan_regions(order)

    def backward(self, kind: BackwardKind) -> BackwardPass:
        """Starts a backward pass over the recorded order.

        Args:
            kind: The kind of the pass.

        Returns:
            The backward pass.

        Raises:
            ValueError: If the bound parameters are closed, or if no forward pass recorded the order.
        """
        self._bound.require_open()
        if self._regions is None:
            raise ValueError(
                f"The module ({self._bound.name}) has no recorded order. Run a forward pass with forward() first."
            )
        return BackwardPass(self._bound, self._regions, kind)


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
    handles, gathers = _bind_weights(plan, groups, streams)
    reductions = _bind_reductions(plan, groups, handles, streams)
    for parameter in plan.parameters:
        for name in parameter.groups:
            groups[name].handles.append(handles[parameter.name])
    return BoundModule(
        module=module,
        groups=list(groups.values()),
        handles=list(handles.values()),
        gathers=gathers,
        reductions=reductions,
        streams=streams,
    )


def _bind_weights(
    plan: ModulePlan, groups: dict[GroupName, BoundGroup], streams: SideStreams
) -> tuple[dict[ParameterName, ParameterHandle], list[WeightGather]]:
    # A parameter without a gather views its local data. The unsharded parameters of a gathered bucket view its
    # weight buffer, so its gather creates them.
    handles: dict[ParameterName, ParameterHandle] = {}
    gathers: list[WeightGather] = []
    gathered: set[ParameterName] = set()
    for bucket in plan.buckets:
        match bucket:
            case GatheredBucketPlan():
                gather = WeightGather(bucket, streams.gather)
                gathers.append(gather)
                handles.update((handle.plan.name, handle) for handle in gather.handles)
                gathered.update(parameter.name for parameter in bucket.parameters)
                for name in bucket.groups:
                    groups[name].gathers.append(gather)
            case LocalBucketPlan():
                # Its parameters get handles over their local data below.
                pass
    for parameter in plan.parameters:
        if parameter.name not in gathered:
            handles[parameter.name] = make_local_handle(parameter)
    return handles, gathers


def _bind_reductions(
    plan: ModulePlan,
    groups: dict[GroupName, BoundGroup],
    handles: dict[ParameterName, ParameterHandle],
    streams: SideStreams,
) -> list[AnyReduction]:
    built: list[tuple[AnyBucketPlan, AnyReduction]] = []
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
    return [reduction for _, reduction in built]


def _new_reduction(bucket: AnyBucketPlan, handles: list[ParameterHandle], streams: SideStreams) -> AnyReduction | None:
    match bucket:
        case LocalBucketPlan():
            return LocalReduction(bucket, handles, streams)
        case GatheredBucketPlan():
            grad_dtype = bucket.grad_dtype
            # A frozen gathered bucket has no gradients.
            if grad_dtype is None:
                return None
            return GatheredReduction(bucket, grad_dtype, handles, streams)
        case _:
            raise ValueError(f"Unknown bucket plan ({type(bucket).__name__}).")
