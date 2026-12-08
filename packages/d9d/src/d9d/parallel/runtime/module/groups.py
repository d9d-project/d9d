import dataclasses
from collections.abc import Generator, Sequence
from contextlib import contextmanager

import torch
from torch import nn

from ..bucket import (
    AnyReduction,
    ParameterHandle,
    WeightGather,
    bind_parameters,
    install_tensor_hook_bridge,
    release_parameter,
)
from ..plan import GroupName, ParameterName, module_path


@dataclasses.dataclass(slots=True)
class BoundGroup:
    """One parameter group of a bound module.

    Attributes:
        name: The name of the group.
        root: The root module of the group.
        handles: The parameters of the group.
        gathers: The weight gathers that the group needs.
        reductions: The gradient reductions of the parameters of the group, in reduction order.
    """

    name: GroupName
    root: nn.Module
    handles: list[ParameterHandle]
    gathers: list[WeightGather]
    reductions: list[AnyReduction]


class ParameterGroups:
    """The parameter groups of one bound module, which put the unsharded weights of a group into its modules."""

    def __init__(self, module: nn.Module, groups: list[BoundGroup]):
        """Constructs the ``ParameterGroups`` object.

        It makes the tensor hooks of the sharded parameters run on the gradients of the unsharded ones.

        Args:
            module: The registered module, which errors name the other modules from.
            groups: The groups of the module.
        """
        self._module = module
        self._groups = groups
        self._closed = False
        for handle in self._handles().values():
            install_tensor_hook_bridge(handle)

    def _handles(self) -> dict[ParameterName, ParameterHandle]:
        # A tied parameter is in several groups.
        return {handle.plan.name: handle for group in self._groups for handle in group.handles}

    @property
    def name(self) -> str:
        """The name of the registered module in errors."""
        return type(self._module).__name__

    @property
    def groups(self) -> list[BoundGroup]:
        """The groups of the module."""
        return self._groups

    def display_name(self, group: BoundGroup) -> str:
        """Returns the name of a group in errors.

        Args:
            group: A group of the module.

        Returns:
            The name of the group, or the class name of the registered module for its own group.
        """
        return group.name or self.name

    def require_open(self):
        """Checks that the groups are not closed.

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
        for group in self._groups:
            if group.root is root:
                return group
        raise ValueError(
            f"The module ({module_path(self._module, root)}) is not the root of a parameter group of the module "
            f"({self.name}). Pass it in the group roots of register()."
        )

    def omitted(self, order: Sequence[BoundGroup | None]) -> list[str]:
        """Returns the names of the parameters that no group of an order holds.

        Args:
            order: The group of each region, or ``None`` for a region without a group.

        Returns:
            The names of the parameters.
        """
        used = {handle.plan.name for group in order if group is not None for handle in group.handles}
        return [name for name in self._handles() if name not in used]

    @contextmanager
    def weights(self, group: BoundGroup, next_group: BoundGroup | None) -> Generator[None, None, None]:
        """Puts the unsharded weights of a group into its modules, as ``ModuleParameters.group_weights()`` does.

        Args:
            group: The group.
            next_group: The group of the next region, or ``None``.
        """
        # A fresh event for every region: the sharded weights can change between regions, e.g. by an optimizer step
        # before an evaluation. In steady state, the gather stream already waits for the previous region, so the event
        # adds no wait.
        weights_written = torch.cuda.current_stream().record_event()
        for gather in group.gathers:
            gather.start(weights_written)
            gather.finish()
        # The gathers of this group start first, so the prefetch does not delay them.
        following = [] if next_group is None else next_group.gathers
        for gather in following:
            gather.start(weights_written)

        bind_parameters(group.handles, unsharded=True)
        try:
            yield
        finally:
            bind_parameters(group.handles, unsharded=False)
            for gather in group.gathers:
                # A gather that the next group uses too stays, otherwise that group gathers it again.
                if gather not in following:
                    gather.free()

    def close(self):
        """Removes the hooks and frees the unsharded parameters.

        Afterwards, ``require_open()`` raises.
        """
        for handle in self._handles().values():
            release_parameter(handle)
        self._closed = True
