import dataclasses
from typing import Self

from torch import Tensor, nn

from d9d.parallel.placement import local_tensor

from ..plan import ParameterPlan


def _new_unsharded(plan: ParameterPlan, data: Tensor) -> nn.Parameter:
    # Without training, a backward pass for input gradients must not leave gradients on the unsharded parameters.
    unsharded = nn.Parameter(data, requires_grad=plan.trainable)
    unsharded.grad_dtype = plan.sharded.grad_dtype
    return unsharded


# Compared by identity, so that sets of handles need no id().
@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class ParameterHandle:
    """One parameter while it is bound: its plan and the unsharded parameter that regions compute with.

    Attributes:
        plan: The plan of the parameter.
        unsharded: The local parameter that regions compute with. Autograd writes its gradient. It requires a gradient
            only if the plan is trainable, and its gradient has the ``grad_dtype`` of the sharded parameter.
        local: Whether the unsharded parameter views the local data of the sharded parameter, rather than a weight
            buffer.
    """

    plan: ParameterPlan
    unsharded: nn.Parameter
    local: bool

    @classmethod
    def over_buffer(cls, plan: ParameterPlan, data: Tensor) -> Self:
        """Creates the handle of a gathered parameter.

        Args:
            plan: The plan of the parameter.
            data: The view of the parameter in a weight buffer.

        Returns:
            The handle. Its unsharded parameter views ``data``.
        """
        return cls(plan=plan, unsharded=_new_unsharded(plan, data), local=False)

    @classmethod
    def over_local_data(cls, plan: ParameterPlan) -> Self:
        """Creates the handle of a parameter without a gather.

        Args:
            plan: The plan of the parameter.

        Returns:
            The handle. Its unsharded parameter views the local data of the sharded parameter.
        """
        return cls(plan=plan, unsharded=_new_unsharded(plan, local_tensor(plan.sharded.data).detach()), local=True)

    def put_unsharded(self):
        """Puts the unsharded parameter into every module that holds the parameter."""
        if self.local:
            # A checkpoint load or an offload can swap the data of the sharded parameter, e.g. offload_tensor().
            self.unsharded.data = local_tensor(self.plan.sharded.data)
        self._put(self.unsharded)

    def put_sharded(self):
        """Puts the sharded parameter back into every module that holds the parameter."""
        self._put(self.plan.sharded)

    def _put(self, parameter: nn.Parameter):
        for owner in self.plan.owners:
            # ruff: ignore[private-member-access] - the swap runs around every region, so it skips the nn.Module checks
            owner.module._parameters[owner.name] = parameter

    def run_post_accumulate_hooks(self):
        """Runs the post-accumulate-grad hooks of the sharded parameter."""
        sharded = self.plan.sharded
        # A copy of the hooks, because a hook can remove itself.
        # ruff: ignore[private-member-access] - no public reader
        hooks = list((sharded._post_accumulate_grad_hooks or {}).values())
        for hook in hooks:
            hook(sharded)

    def release(self):
        """Frees the data and the gradient of the unsharded parameter."""
        # A graph that the caller still holds, e.g. through a logged loss, keeps the unsharded parameter alive. So it
        # must keep neither the gradient buffer nor the local data, which an offload replaces.
        self.unsharded.grad = None
        self.unsharded.data = self.unsharded.data.new_empty(0)
