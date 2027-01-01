import dataclasses
from typing import Any, cast

import d9d_pytree as pytree
import torch
from torch import nn

from d9d.parallel.runtime import ForwardPass, ModuleBinding, Region
from d9d.pipelining.api import ForwardSteps, ModuleSupportsResumableForward
from d9d.pipelining.api.steps import ForwardBoundary, drive_steps

from .graph import Cut, RegionGraph, RegionSegments, Segment, entered
from .inputs import StageInputs


@dataclasses.dataclass(frozen=True, slots=True)
class StageForward:
    """A forward pass of a stage, kept for its backward pass.

    Attributes:
        outputs: The outputs of the stage, whose differentiable tensors are leaves of ``graph``.
        graph: The autograd graph of the pass, cut at the boundaries of its regions.
    """

    outputs: Any
    graph: RegionGraph


class _ForwardRun:
    """A forward pass of a stage while it runs: its regions and the cuts of its graph."""

    def __init__(self, forward: ForwardPass, inputs: StageInputs):
        """Constructs the ``_ForwardRun`` object.

        Args:
            forward: The forward pass of the runtime.
            inputs: The inputs of the stage.
        """
        self._forward = forward
        self._inputs = inputs
        # The leaf of each tensor that crossed a boundary. A leaf maps to itself, so it crosses as it is.
        self._leaf_of: dict[torch.Tensor, torch.Tensor] = {leaf: leaf for leaf in inputs.leaves}
        # The leaves that the next segment can read.
        self._reads = list(inputs.leaves)
        self._leading: list[Segment] = []
        self._regions: list[RegionSegments] = []
        self._segment: Segment | None = None
        self._open_region: Region | None = None

    def _start_segment(self, in_region: bool):
        segment = Segment(reads=list(self._reads))
        if in_region:
            self._regions.append(RegionSegments(region=segment))
        elif self._regions:
            self._regions[-1].after.append(segment)
        else:
            self._leading.append(segment)
        self._segment = segment

    def _cut_tensor(self, value: Any) -> Any:
        if not isinstance(value, torch.Tensor) or not value.requires_grad:
            return value
        leaf = self._leaf_of.get(value)
        if leaf is None:
            leaf = value.detach().requires_grad_()
            # A cut happens only at a boundary or at the end, so a segment is open.
            cast(Segment, self._segment).cuts.append(Cut(output=value, leaf=leaf))
            self._leaf_of[value] = leaf
            self._leaf_of[leaf] = leaf
            self._reads.append(leaf)
        return leaf

    def _cut(self, tree: Any) -> Any:
        leaves, spec = pytree.tree_flatten(tree)
        return pytree.tree_unflatten(spec, [self._cut_tensor(leaf) for leaf in leaves])

    def _enter(self, root: nn.Module) -> Region:
        region = self._forward.enter(root)
        self._start_segment(in_region=True)
        return region

    def _exit_open_region(self, error: BaseException | None):
        if self._open_region is not None:
            region, self._open_region = self._open_region, None
            region.exit(error)

    def _cross(self, boundary: ForwardBoundary) -> Any:
        state = self._cut(boundary.state)
        self._exit_open_region(None)
        if boundary.module is None:
            self._start_segment(in_region=False)
        else:
            self._open_region = self._enter(boundary.module)
        return state

    def run(self, module: nn.Module, inputs: Any, shared: Any) -> Any:
        """Runs the forward pass of a stage module.

        Args:
            module: The module of the stage.
            inputs: The inputs that the stage computes with.
            shared: The shared inputs of the microbatch.

        Returns:
            The outputs of the stage, whose differentiable tensors are leaves.

        Raises:
            TypeError: If ``forward_steps()`` yields an object other than a ``ForwardBoundary``.
        """
        if not isinstance(module, ModuleSupportsResumableForward):
            with entered(self._enter(module)):
                return self._cut(module(inputs, shared))
        self._start_segment(in_region=False)
        outputs = self._cut(
            drive_steps(module.forward_steps(ForwardSteps(module, eager=False), inputs, shared), self._cross)
        )
        # The outer forward_steps() finishes its open region when it returns.
        self._exit_open_region(None)
        return outputs

    def graph(self) -> RegionGraph:
        """Returns the cut graph of the finished forward pass.

        Returns:
            The graph.
        """
        return RegionGraph(self._inputs, self._leading, self._regions)

    def fail(self, error: BaseException):
        """Ends the open region and the forward pass with the error of the forward pass."""
        self._exit_open_region(error)
        self._forward.finish(error)


def run_forward(binding: ModuleBinding, module: nn.Module, inputs: Any, shared: Any) -> StageForward:
    """Runs a forward pass of a stage region by region, and cuts its autograd graph at the boundaries.

    A module with ``forward_steps()`` runs one region per boundary that enters a module. Its code before the first
    region, between a finished region and the next one, and after the last one runs outside every region. Another
    module runs ``forward()`` in one region.

    Args:
        binding: The binding of ``module``, which runs the forward pass.
        module: The module of the stage.
        inputs: The inputs of the stage as a PyTree.
        shared: The shared inputs of the microbatch.

    Returns:
        The outputs and the cut graph of the forward pass.

    Raises:
        ValueError: If a tensor of ``shared`` requires a gradient.
        TypeError: If ``forward_steps()`` yields an object other than a ``ForwardBoundary``.
    """
    # Any region can read the shared inputs, but they get no leaf in the graph of a region.
    if any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in pytree.tree_leaves(shared)):
        raise ValueError(
            "A tensor of the shared inputs requires a gradient, but the stages do not compute gradients of the "
            "shared inputs. Detach it, or pass it in the inputs."
        )
    stage_inputs = StageInputs(inputs)
    forward = binding.start_forward()
    run = _ForwardRun(forward, stage_inputs)
    try:
        outputs = run.run(module, stage_inputs.tree, shared)
    except BaseException as error:
        run.fail(error)
        raise
    forward.finish()
    return StageForward(outputs=outputs, graph=run.graph())
