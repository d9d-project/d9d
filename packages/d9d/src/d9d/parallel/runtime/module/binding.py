import dataclasses

from torch import nn

from ..bucket import GatheredReduction, LocalReduction, ParameterHandle, Reduction, SideStreams, WeightGather
from ..plan import AnyBucketPlan, GatheredBucketPlan, GroupName, LocalBucketPlan, ModulePlan
from .bound_module import BoundModule
from .group import BoundGroup
from .regions import BackwardPass, ForwardPass


class ModuleBinding:
    """The binding of one registered module, which starts its forward and backward passes over the recorded order."""

    def __init__(self, bound: BoundModule):
        """Constructs the ``ModuleBinding`` object.

        Args:
            bound: The bound module.
        """
        self._bound = bound

    def start_forward(self) -> ForwardPass:
        """Starts a forward pass of the module.

        Returns:
            The forward pass, which runs until its ``finish()``.

        Raises:
            ValueError: If the bound parameters are closed.
        """
        return ForwardPass(self._bound)

    def start_backward(self, final: bool) -> BackwardPass:
        """Starts a backward pass that writes weight gradients, over the recorded order.

        A gathered bucket reduce-scatters its gradients once no running pass writes them.

        Args:
            final: Whether no later pass of the module in the step writes weight gradients. The final pass also sums
                the gradients across replicas.

        Returns:
            The backward pass.

        Raises:
            ValueError: If the bound parameters are closed, or if no forward pass recorded the order.
        """
        return BackwardPass(self._bound, writes=True, final=final)

    def start_backward_input(self) -> BackwardPass:
        """Starts a backward pass that writes no weight gradients, over the recorded order.

        The pass reduces nothing, e.g. the input pass of a split backward pass.

        Returns:
            The backward pass.

        Raises:
            ValueError: If the bound parameters are closed, or if no forward pass recorded the order.
        """
        return BackwardPass(self._bound, writes=False, final=False)


@dataclasses.dataclass(frozen=True, slots=True)
class _BoundBucket:
    """A bucket of a module while it is bound.

    Attributes:
        groups: The groups that hold the parameters of the bucket.
        handles: The parameters of the bucket.
        gather: The weight gather, or ``None`` in a local bucket.
        reduction: The gradient reduction, or ``None`` in a frozen bucket.
    """

    groups: frozenset[GroupName]
    handles: tuple[ParameterHandle, ...]
    gather: WeightGather | None
    reduction: Reduction | None


def bind_module(module: nn.Module, plan: ModulePlan, streams: SideStreams) -> BoundModule:
    """Builds the unsharded parameters, the weight gathers and the gradient reductions of a registered module.

    Args:
        module: The registered module.
        plan: The plan of the module.
        streams: The side streams of the runtime.

    Returns:
        The bound module.
    """
    buckets: list[_BoundBucket] = []
    try:
        for bucket in plan.buckets:
            buckets.append(_bind_bucket(bucket, streams))
    except Exception:
        # The gradients of the sharded parameters would keep the gradient memory of the built reductions.
        for built in buckets:
            _close_bucket(built)
        raise

    handles = {handle.plan.name: handle for bucket in buckets for handle in bucket.handles}
    # A parameter without a bucket has neither a gather nor a gradient, so regions compute with its local data.
    for parameter in plan.parameters:
        if parameter.name not in handles:
            handles[parameter.name] = ParameterHandle.over_local_data(parameter)

    groups = [
        BoundGroup(
            name=name,
            root=root,
            handles=tuple(handles[parameter.name] for parameter in plan.parameters if name in parameter.groups),
            gathers=tuple(bucket.gather for bucket in buckets if bucket.gather is not None and name in bucket.groups),
            reductions=tuple(
                bucket.reduction for bucket in buckets if bucket.reduction is not None and name in bucket.groups
            ),
        )
        for name, root in plan.roots.items()
    ]
    return BoundModule(name=plan.name, module=module, groups=groups, streams=streams)


def _bind_bucket(bucket: AnyBucketPlan, streams: SideStreams) -> _BoundBucket:
    match bucket:
        case GatheredBucketPlan():
            # The unsharded parameters of a gathered bucket view its weight buffer, so its gather creates them.
            gather = WeightGather(bucket, streams.gather)
            handles = gather.handles
            reduction = (
                None if bucket.grad_dtype is None else GatheredReduction(bucket, bucket.grad_dtype, handles, streams)
            )
            return _BoundBucket(groups=bucket.groups, handles=handles, gather=gather, reduction=reduction)
        case LocalBucketPlan():
            handles = tuple(ParameterHandle.over_local_data(slot.parameter) for slot in bucket.slots)
            return _BoundBucket(
                groups=bucket.groups, handles=handles, gather=None, reduction=LocalReduction(bucket, handles, streams)
            )
        case _:
            raise ValueError(f"Unknown bucket plan ({type(bucket).__name__}).")


def _close_bucket(bucket: _BoundBucket):
    if bucket.reduction is not None:
        bucket.reduction.close()
    if bucket.gather is not None:
        bucket.gather.close()
    else:
        for handle in bucket.handles:
            handle.release()
