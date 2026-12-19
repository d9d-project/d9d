import dataclasses
from collections.abc import Coroutine
from typing import Any

import d9d_pytree as pytree
import torch
from d9d_autograd.split_backward import (
    PendingWeightBackward,
    stage_backward_full,
    stage_backward_input,
    stage_backward_weight,
)
from torch import nn

from d9d.parallel.runtime import BackwardPass, ForwardPass, Region
from d9d.pipelining.api import ForwardSteps, ModuleSupportsResumableForward
from d9d.pipelining.api.steps import ForwardBoundary


@dataclasses.dataclass(slots=True)
class _RegionCut:
    """One region of a forward pass and the tensors that leave it.

    Attributes:
        start: The number of leaves that existed when the region began. The region can read only these.
        outputs: The tensors that the region computed and that crossed a boundary.
        leaves: The leaves that replace ``outputs`` after the boundary, in the same order.
        pending: The weight backward that an input pass deferred, or ``None``.
    """

    start: int
    outputs: list[torch.Tensor] = dataclasses.field(default_factory=list)
    leaves: list[torch.Tensor] = dataclasses.field(default_factory=list)
    pending: PendingWeightBackward | None = None


def _accumulate(grads: dict[torch.Tensor, torch.Tensor], tensors: list[torch.Tensor], values: list[Any]):
    for tensor, value in zip(tensors, values, strict=True):
        if value is None:
            continue
        previous = grads.get(tensor)
        grads[tensor] = value if previous is None else previous + value


class RegionGraph:
    """The autograd graph of one forward pass of a stage, cut at the boundaries of its regions.

    Each region gets a graph of its own: every differentiable tensor that crosses a boundary becomes a new leaf. So a
    backward pass runs region by region, each inside the matching region of a ``BackwardPass``.
    """

    def __init__(self, inputs: Any):
        """Constructs the ``RegionGraph`` object.

        Args:
            inputs: The inputs of the stage as a PyTree.
        """
        self._inputs = [leaf for leaf in pytree.tree_leaves(inputs) if isinstance(leaf, torch.Tensor)]
        # The leaves that start the graph of a region: the inputs of the stage and the cut outputs of the regions.
        self._leaves = [tensor for tensor in self._inputs if tensor.requires_grad]
        self._is_leaf = set(self._leaves)
        # The leaf of each tensor that crossed a boundary, so that it crosses once.
        self._cuts: dict[torch.Tensor, torch.Tensor] = {}
        self._regions: list[_RegionCut] = []
        # The region that a resumable forward has open.
        self._open_region: Region | None = None

    def _enter(self, forward: ForwardPass, root: nn.Module) -> Region:
        region = forward.enter(root)
        self._regions.append(_RegionCut(start=len(self._leaves)))
        return region

    def _cut_tensor(self, value: Any) -> Any:
        if not isinstance(value, torch.Tensor) or not value.requires_grad or value in self._is_leaf:
            return value
        leaf = self._cuts.get(value)
        if leaf is not None:
            return leaf
        if not self._regions:
            raise ValueError(
                "A differentiable tensor crosses a boundary before the first region. Compute it inside a region."
            )
        leaf = value.detach().requires_grad_()
        # A tensor computed between two regions belongs to the region before it, whose backward pass reaches it.
        region = self._regions[-1]
        region.outputs.append(value)
        region.leaves.append(leaf)
        self._cuts[value] = leaf
        self._leaves.append(leaf)
        self._is_leaf.add(leaf)
        return leaf

    def _cut(self, state: Any) -> Any:
        leaves, spec = pytree.tree_flatten(state)
        return pytree.tree_unflatten(spec, [self._cut_tensor(leaf) for leaf in leaves])

    def forward(self, forward: ForwardPass, module: nn.Module, inputs: Any, shared: Any) -> Any:
        """Runs the forward pass of a stage region by region.

        A module with ``forward_steps()`` runs one region per boundary that enters a module. Another module runs
        ``forward()`` in one region.

        Args:
            forward: The forward pass of the module.
            module: The module of the stage.
            inputs: The inputs of the stage.
            shared: The shared inputs of the microbatch.

        Returns:
            The outputs of the stage, whose differentiable tensors are leaves of this graph.

        Raises:
            TypeError: If ``forward_steps()`` yields an object other than a ``ForwardBoundary``.
            ValueError: If a differentiable tensor crosses a boundary before the first region.
        """
        if not isinstance(module, ModuleSupportsResumableForward):
            region = self._enter(forward, module)
            try:
                outputs = self._cut(module(inputs, shared))
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()
            return outputs

        coroutine = module.forward_steps(ForwardSteps(), inputs, shared)
        try:
            return self._run_boundaries(forward, coroutine)
        except BaseException as error:
            if self._open_region is not None:
                region, self._open_region = self._open_region, None
                region.exit(error)
            raise
        finally:
            coroutine.close()

    def _run_boundaries(self, forward: ForwardPass, coroutine: Coroutine[Any, Any, Any]) -> Any:
        state: Any = None
        while True:
            try:
                boundary = coroutine.send(state)
            except StopIteration as completed:
                outputs = self._cut(completed.value)
                # The outer forward_steps() finishes its open region when it returns.
                self._exit_open_region()
                return outputs
            if not isinstance(boundary, ForwardBoundary):
                raise TypeError("forward_steps() must yield only ForwardBoundary events. Use ForwardSteps.")
            state = self._cut(boundary.state)
            self._exit_open_region()
            if boundary.module is not None:
                self._open_region = self._enter(forward, boundary.module)

    def _exit_open_region(self):
        if self._open_region is not None:
            region, self._open_region = self._open_region, None
            region.exit()

    def _seed(self, outputs: list[torch.Tensor], output_grads: list[torch.Tensor] | None) -> dict[torch.Tensor, Any]:
        grads: dict[torch.Tensor, Any] = {}
        if output_grads is None:
            # The loss reads only the outputs, which are leaves, so its backward pass leaves every region alone.
            _accumulate(grads, self._leaves, stage_backward_full(outputs, None, self._leaves))
        else:
            seeded = [
                (output, grad) for output, grad in zip(outputs, output_grads, strict=True) if output.requires_grad
            ]
            _accumulate(grads, [output for output, _ in seeded], [grad for _, grad in seeded])
        return grads

    def _region_seed(
        self, cut: _RegionCut, grads: dict[torch.Tensor, Any]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        seeded = [
            (output, grads.pop(leaf)) for output, leaf in zip(cut.outputs, cut.leaves, strict=True) if leaf in grads
        ]
        return [output for output, _ in seeded], [grad for _, grad in seeded]

    def _input_grads(self, grads: dict[torch.Tensor, Any]) -> list[torch.Tensor | None]:
        return [grads.get(tensor) if tensor.requires_grad else None for tensor in self._inputs]

    def backward_full(
        self, backward: BackwardPass, outputs: list[torch.Tensor], output_grads: list[torch.Tensor] | None
    ) -> list[torch.Tensor | None]:
        """Runs a full backward pass region by region and accumulates the weight gradients.

        Args:
            backward: The backward pass of the module, of the kind ``intermediate`` or ``final``.
            outputs: The outputs to start from: the loss, or the outputs of the stage.
            output_grads: The gradients of ``outputs``, or ``None`` for the loss.

        Returns:
            The gradients of the input tensors of the stage, in the order of its PyTree, ``None`` for an input without
            a gradient.
        """
        grads = self._seed(outputs, output_grads)
        for cut in reversed(self._regions):
            region = backward.enter()
            try:
                region_outputs, region_grads = self._region_seed(cut, grads)
                if region_outputs:
                    inputs = self._leaves[: cut.start]
                    _accumulate(grads, inputs, stage_backward_full(region_outputs, region_grads, inputs))
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()
        return self._input_grads(grads)

    def backward_input(
        self, backward: BackwardPass, outputs: list[torch.Tensor], output_grads: list[torch.Tensor] | None
    ) -> list[torch.Tensor | None]:
        """Runs the input part of a split backward pass region by region and keeps the weight part of each region.

        Args:
            backward: The backward pass of the module, of the kind ``inputs``.
            outputs: The outputs to start from: the loss, or the outputs of the stage.
            output_grads: The gradients of ``outputs``, or ``None`` for the loss.

        Returns:
            The gradients of the input tensors of the stage, in the order of its PyTree, ``None`` for an input without
            a gradient.
        """
        grads = self._seed(outputs, output_grads)
        for cut in reversed(self._regions):
            region = backward.enter()
            try:
                region_outputs, region_grads = self._region_seed(cut, grads)
                if region_outputs:
                    inputs = self._leaves[: cut.start]
                    # The modules hold the unsharded weights of the region only inside it.
                    input_grads, cut.pending = stage_backward_input(
                        region_outputs, region_grads, inputs, region.parameters
                    )
                    _accumulate(grads, inputs, input_grads)
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()
        return self._input_grads(grads)

    def backward_weight(self, backward: BackwardPass):
        """Runs the weight parts that ``backward_input()`` kept, region by region.

        Args:
            backward: The backward pass of the module, of the kind ``intermediate`` or ``final``.
        """
        for cut in reversed(self._regions):
            region = backward.enter()
            pending, cut.pending = cut.pending, None
            try:
                if pending is not None:
                    stage_backward_weight(pending)
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()
