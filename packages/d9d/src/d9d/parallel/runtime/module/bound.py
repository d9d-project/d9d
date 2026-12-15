import dataclasses
from collections.abc import Generator, Sequence
from contextlib import contextmanager

import torch
from torch import nn

from ..bucket import (
    AnyReduction,
    BucketGradients,
    ParameterHandle,
    SideStreams,
    WeightGather,
    bind_parameters,
    release_parameter,
)
from ..plan import GroupName, module_path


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


class BoundModule:
    """The unsharded parameters, the weight gathers and the gradient reductions of one registered module while bound."""

    def __init__(
        self,
        module: nn.Module,
        groups: list[BoundGroup],
        handles: list[ParameterHandle],
        gathers: list[WeightGather],
        reductions: list[AnyReduction],
        streams: SideStreams,
    ):
        """Constructs the ``BoundModule`` object.

        Args:
            module: The registered module.
            groups: The groups of the module, which refer to the items of ``handles``, ``gathers`` and
                ``reductions``.
            handles: The parameters of the module, each once.
            gathers: The weight gathers of the module, each once.
            reductions: The gradient reductions of the module, each once.
            streams: The side streams of the runtime.
        """
        self._module = module
        self._groups = groups
        self._handles = handles
        self._gathers = gathers
        self._reductions = reductions
        self._streams = streams
        self._closed = False
        # Whether a backward pass that writes gradients started and did not run all its regions.
        self._unfinished_backward = False

    @property
    def name(self) -> str:
        """The name of the registered module in errors."""
        return type(self._module).__name__

    @property
    def gradients(self) -> list[BucketGradients]:
        """The gradients of the trainable buckets."""
        return [reduction.gradients for reduction in self._reductions]

    def describe(self, order: Sequence[BoundGroup | None]) -> list[str | None]:
        """Returns the names of the groups of an order in errors.

        Args:
            order: The group of each region, or ``None`` for a region without a group.

        Returns:
            The name of each group, with the class name of the registered module for its own group.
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
        used = {id(handle) for group in order if group is not None for handle in group.handles}
        return [handle.plan.name for handle in self._handles if id(handle) not in used]

    def unreduced_groups(self) -> list[str]:
        """Returns the names of the groups that no final backward pass of the step reduced.

        Returns:
            The names of the groups.
        """
        unreduced = [
            group for group in self._groups if any(not reduction.gradients.reduced for reduction in group.reductions)
        ]
        return [name for name in self.describe(unreduced) if name is not None]

    @contextmanager
    def weights(self, group: BoundGroup, next_group: BoundGroup | None) -> Generator[None, None, None]:
        """Puts the unsharded weights of a group into its modules for a region.

        It gathers the weights unless a previous region prefetched or kept them, and starts the gather of
        ``next_group``. On exit, it puts the sharded parameters back and frees the weights of ``group`` that
        ``next_group`` does not use.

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

    def begin_backward(self):
        """Marks the start of a backward pass that writes gradients.

        Raises:
            ValueError: If the previous such pass did not run all its regions, e.g. because a region raised.
        """
        # The gradients of an unfinished pass are partial, and the next pass would add to them.
        if self._unfinished_backward:
            raise ValueError(
                f"A backward pass of the module ({self.name}) did not run all its regions, e.g. because a region "
                "raised. Call zero_grad() before the next backward pass."
            )
        self._unfinished_backward = True

    def end_backward(self):
        """Marks the end of a backward pass that writes gradients and frees its pending gradient buffers.

        The buffers are freed after the reads of the reduce stream, so they do not stay through the forward passes
        that follow.
        """
        self._unfinished_backward = False
        self._streams.pending.free_all()

    def zero_grad(self):
        """Zeroes the gradients, also the partial ones of an unfinished backward pass."""
        for reduction in self._reductions:
            reduction.zero_grad()
        self._unfinished_backward = False

    def invalidate_weights(self):
        """Drops the unsharded weights, so the next region gathers the sharded weights again."""
        for gather in self._gathers:
            gather.invalidate()

    def close(self):
        """Frees the buffers and the unsharded parameters, and sets the gradients of the sharded parameters to ``None``.

        Afterwards, ``require_open()`` raises.
        """
        self.invalidate_weights()
        for reduction in self._reductions:
            reduction.close()
        for handle in self._handles:
            release_parameter(handle)
        self._closed = True
