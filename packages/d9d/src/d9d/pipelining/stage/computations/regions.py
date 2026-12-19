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
class _Segment:
    """A part of a forward pass between two boundaries and the tensors that leave it.

    Attributes:
        start: The number of leaves that existed when the segment began. The segment can read only these.
        in_region: Whether the segment is a region of the parameter runtime. Code between a finished region and the
            next one forms a segment outside every region, which reads no parameters.
        outputs: The tensors that the segment computed and that crossed a boundary.
        leaves: The leaves that replace ``outputs`` after the boundary, in the same order.
        pending: The weight backward that an input pass deferred, or ``None``.
    """

    start: int
    in_region: bool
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

    Each region gets a graph of its own: every differentiable tensor that crosses a boundary becomes a new leaf, and so
    does every differentiable input of the stage. So a backward pass runs region by region, each inside the matching
    region of a ``BackwardPass``.
    """

    def __init__(self, inputs: Any):
        """Constructs the ``RegionGraph`` object.

        Args:
            inputs: The inputs of the stage as a PyTree.
        """
        leaves, spec = pytree.tree_flatten(inputs)
        self._inputs = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]
        # The regions read leaves of their own, so that their backward passes neither stop at nor run through the graph
        # that produced the inputs.
        self._input_leaves = {
            tensor: tensor.detach().requires_grad_() for tensor in self._inputs if tensor.requires_grad
        }
        self.inputs = pytree.tree_unflatten(spec, [self._input_leaves.get(leaf, leaf) for leaf in leaves])
        # The leaves that start the graph of a segment: the inputs of the stage and the cut outputs of the segments.
        self._leaves = list(self._input_leaves.values())
        self._is_leaf = set(self._leaves)
        # The leaf of each tensor that crossed a boundary, so that it crosses once.
        self._cuts: dict[torch.Tensor, torch.Tensor] = {}
        self._segments: list[_Segment] = []
        # The region that a resumable forward has open.
        self._open_region: Region | None = None

    def _begin(self, in_region: bool):
        self._segments.append(_Segment(start=len(self._leaves), in_region=in_region))

    def _enter(self, forward: ForwardPass, root: nn.Module) -> Region:
        region = forward.enter(root)
        self._begin(in_region=True)
        return region

    def _cut_tensor(self, value: Any) -> Any:
        if not isinstance(value, torch.Tensor) or not value.requires_grad or value in self._is_leaf:
            return value
        leaf = self._cuts.get(value)
        if leaf is not None:
            return leaf
        leaf = value.detach().requires_grad_()
        segment = self._segments[-1]
        segment.outputs.append(value)
        segment.leaves.append(leaf)
        self._cuts[value] = leaf
        self._leaves.append(leaf)
        self._is_leaf.add(leaf)
        return leaf

    def _cut(self, state: Any) -> Any:
        leaves, spec = pytree.tree_flatten(state)
        return pytree.tree_unflatten(spec, [self._cut_tensor(leaf) for leaf in leaves])

    def forward(self, forward: ForwardPass, module: nn.Module, shared: Any) -> Any:
        """Runs the forward pass of a stage on ``inputs`` region by region.

        A module with ``forward_steps()`` runs one region per boundary that enters a module. Its code before the first
        region and between a finished region and the next one runs outside every region. Another module runs
        ``forward()`` in one region.

        Args:
            forward: The forward pass of the module.
            module: The module of the stage.
            shared: The shared inputs of the microbatch.

        Returns:
            The outputs of the stage, whose differentiable tensors are leaves of this graph.

        Raises:
            TypeError: If ``forward_steps()`` yields an object other than a ``ForwardBoundary``.
        """
        try:
            if not isinstance(module, ModuleSupportsResumableForward):
                region = self._enter(forward, module)
                try:
                    outputs = self._cut(module(self.inputs, shared))
                except BaseException as error:
                    region.exit(error)
                    raise
                region.exit()
                return outputs

            coroutine = module.forward_steps(ForwardSteps(), self.inputs, shared)
            try:
                return self._run_boundaries(forward, coroutine)
            except BaseException as error:
                if self._open_region is not None:
                    region, self._open_region = self._open_region, None
                    region.exit(error)
                raise
            finally:
                coroutine.close()
        finally:
            # Only the forward pass cuts tensors.
            self._cuts.clear()
            self._is_leaf.clear()

    def _run_boundaries(self, forward: ForwardPass, coroutine: Coroutine[Any, Any, Any]) -> Any:
        self._begin(in_region=False)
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
            else:
                self._begin(in_region=False)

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

    def _segment_seed(
        self, segment: _Segment, grads: dict[torch.Tensor, Any]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        seeded = [
            (output, grads.pop(leaf))
            for output, leaf in zip(segment.outputs, segment.leaves, strict=True)
            if leaf in grads
        ]
        return [output for output, _ in seeded], [grad for _, grad in seeded]

    def _release(self, segment: _Segment):
        # The segments before this one do not read its leaves, so they go with its outputs.
        segment.outputs, segment.leaves = [], []
        del self._leaves[segment.start :]

    def _input_grads(self, grads: dict[torch.Tensor, Any]) -> list[torch.Tensor | None]:
        return [grads.get(self._input_leaves[tensor]) if tensor.requires_grad else None for tensor in self._inputs]

    def _backward_segment(self, segment: _Segment, grads: dict[torch.Tensor, Any], split: bool, region: Region | None):
        outputs, output_grads = self._segment_seed(segment, grads)
        if not outputs:
            return
        inputs = self._leaves[: segment.start]
        if split and region is not None:
            # The modules hold the unsharded weights of the region only inside it.
            input_grads, segment.pending = stage_backward_input(outputs, output_grads, inputs, region.parameters)
        else:
            # A segment outside every region reads no weights, so the input part is the whole backward pass.
            input_grads = stage_backward_full(outputs, output_grads, inputs)
        _accumulate(grads, inputs, input_grads)

    def _visits(self) -> list[list[_Segment]]:
        # Each region of a backward pass also runs the segments outside regions around it: the ones after it in
        # forward order, and before the first region, the ones before it. So their errors fail the backward pass.
        visits: list[list[_Segment]] = []
        leading: list[_Segment] = []
        for segment in self._segments:
            if segment.in_region:
                visits.append([*leading, segment])
                leading = []
            elif visits:
                visits[-1].append(segment)
            else:
                leading.append(segment)
        return visits

    def _backward(
        self,
        backward: BackwardPass,
        outputs: list[torch.Tensor],
        output_grads: list[torch.Tensor] | None,
        split: bool,
    ) -> list[torch.Tensor | None]:
        visits = self._visits()
        if not visits:
            # A stage without regions reads no parameters, so its backward pass needs no region.
            grads = self._seed(outputs, output_grads)
            for segment in reversed(self._segments):
                self._backward_segment(segment, grads, split, None)
            return self._input_grads(grads)
        grads: dict[torch.Tensor, Any] | None = None
        for visit in reversed(visits):
            region = backward.enter()
            try:
                # The seed reads no weights either, so it runs inside the first region of the pass.
                if grads is None:
                    grads = self._seed(outputs, output_grads)
                for segment in reversed(visit):
                    self._backward_segment(segment, grads, split, region if segment.in_region else None)
                    self._release(segment)
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()
        return self._input_grads({} if grads is None else grads)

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
        return self._backward(backward, outputs, output_grads, split=False)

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
        return self._backward(backward, outputs, output_grads, split=True)

    def backward_weight(self, backward: BackwardPass):
        """Runs the weight parts that ``backward_input()`` kept, region by region.

        Args:
            backward: The backward pass of the module, of the kind ``intermediate`` or ``final``.
        """
        for segment in reversed(self._segments):
            if not segment.in_region:
                continue
            region = backward.enter()
            pending, segment.pending = segment.pending, None
            try:
                if pending is not None:
                    stage_backward_weight(pending)
            except BaseException as error:
                region.exit(error)
                raise
            region.exit()

    def backward_into_inputs(self, input_grads: list[torch.Tensor | None]):
        """Passes the gradients of the inputs on to the inputs themselves, as an ordinary backward pass does.

        A leaf input accumulates its gradient, and an input that another graph computed continues its backward pass.

        Args:
            input_grads: The gradients that a backward pass of this graph returned.
        """
        # An input that the PyTree holds several times gets its gradient once.
        seeded = {tensor: grad for tensor, grad in zip(self._inputs, input_grads, strict=True) if grad is not None}
        if seeded:
            torch.autograd.backward(list(seeded), list(seeded.values()))
