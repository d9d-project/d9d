import dataclasses
from collections.abc import Sequence

from torch import Tensor, nn

from ..plan import ParameterPlan, local_tensor


@dataclasses.dataclass(slots=True)
class ParameterHandle:
    """One parameter while it is bound: its plan and the unsharded parameter that regions compute with.

    Attributes:
        plan: The plan of the parameter.
        unsharded: The local parameter that regions compute with. Autograd writes its gradient.
    """

    plan: ParameterPlan
    unsharded: nn.Parameter


def new_unsharded(plan: ParameterPlan, data: Tensor) -> nn.Parameter:
    """Creates the unsharded parameter of a plan over a tensor.

    Args:
        plan: The plan of the parameter.
        data: The tensor that the unsharded parameter wraps.

    Returns:
        The unsharded parameter. It requires a gradient only if the plan is trainable, and its gradient has the
        ``grad_dtype`` of the sharded parameter.
    """
    # Without training, a backward pass for input gradients must not leave gradients on the unsharded parameters.
    unsharded = nn.Parameter(data, requires_grad=plan.grad_dtype is not None)
    unsharded.grad_dtype = plan.sharded.grad_dtype
    return unsharded


def make_local_handle(plan: ParameterPlan) -> ParameterHandle:
    """Creates the handle of a parameter without a gather.

    Args:
        plan: The plan of the parameter.

    Returns:
        The handle. Its unsharded parameter views the local data.
    """
    local = local_tensor(plan.sharded.data).detach()
    return ParameterHandle(plan=plan, unsharded=new_unsharded(plan, local))


def run_post_accumulate_hooks(handle: ParameterHandle):
    """Runs the post-accumulate-grad hooks of the sharded parameter.

    Args:
        handle: The parameter.
    """
    sharded = handle.plan.sharded
    # A copy of the hooks, because a hook can remove itself.
    # ruff: ignore[private-member-access] - no public reader
    hooks = list((sharded._post_accumulate_grad_hooks or {}).values())
    for hook in hooks:
        hook(sharded)


def bind_parameters(handles: Sequence[ParameterHandle], unsharded: bool):
    """Puts the unsharded or the sharded parameters into every module that holds them.

    Args:
        handles: The parameters.
        unsharded: Whether to put the unsharded parameters. Otherwise, it puts the sharded ones back.
    """
    for handle in handles:
        parameter = handle.unsharded if unsharded else handle.plan.sharded
        for module, name in handle.plan.owners:
            # ruff: ignore[private-member-access] - the swap runs around every region, so it skips the nn.Module checks
            module._parameters[name] = parameter


def release_parameter(handle: ParameterHandle):
    """Frees the data and the gradient of the unsharded parameter of a parameter.

    Args:
        handle: The parameter.
    """
    # A graph that the caller still holds, e.g. through a logged loss, keeps the unsharded parameter alive. So it
    # must keep neither the gradient buffer nor the local data, which an offload replaces.
    handle.unsharded.grad = None
    handle.unsharded.data = handle.unsharded.data.new_empty(0)
