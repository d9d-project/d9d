import dataclasses
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Generic, cast

import d9d_pytree as pytree
import torch
from d9d_autograd.split_backward import (
    PendingWeightBackward,
    stage_backward_full,
    stage_backward_input,
    stage_backward_weight,
)

from d9d.parallel.runtime import ModuleBinding, Region
from d9d.pipelining.api import TStageTransfer

from .inputs import StageInputs


@dataclasses.dataclass(slots=True)
class BackwardSeedLoss:
    """Backward seed for the last stage.

    The produced output does not leave the pipeline, so the backward pass is seeded directly from the scalar
    loss with an implicit unit gradient.

    Attributes:
        loss: The scalar loss produced by the last stage.
    """

    loss: torch.Tensor


@dataclasses.dataclass(slots=True)
class BackwardSeedTransfer(Generic[TStageTransfer]):
    """Backward seed for a non-last stage.

    The backward pass propagates the gradients received from the next stage through the transfer this stage
    produced in the forward pass.

    Attributes:
        outputs: The ``StageTransfer`` this stage produced in the forward pass.
        output_grads: The gradients of the loss w.r.t. ``outputs``, received from the next stage.
    """

    outputs: TStageTransfer
    output_grads: TStageTransfer


BackwardSeed = BackwardSeedLoss | BackwardSeedTransfer[TStageTransfer]


@dataclasses.dataclass(frozen=True, slots=True)
class Cut:
    """A tensor that crossed a boundary, and the leaf that replaces it after the boundary.

    Attributes:
        output: The tensor that the segment before the boundary computed.
        leaf: The leaf that the code after the boundary reads.
    """

    output: torch.Tensor
    leaf: torch.Tensor


@dataclasses.dataclass(slots=True)
class Segment:
    """A part of a forward pass between two boundaries and the tensors that leave it.

    Attributes:
        reads: The leaves that the segment can read: those of the inputs of the stage and of the cuts before it.
        cuts: The tensors that the segment computed and that crossed a boundary.
    """

    reads: list[torch.Tensor]
    cuts: list[Cut] = dataclasses.field(default_factory=list)


@dataclasses.dataclass(slots=True)
class RegionSegments:
    """A segment that ran in a region of the parameter runtime, and the segments outside every region after it.

    Code between a finished region and the next one reads no parameters. Its backward pass runs in the region before it,
    so its errors fail the backward pass.

    Attributes:
        region: The segment that ran in the region.
        after: The segments outside every region up to the next region, in forward order.
    """

    region: Segment
    after: list[Segment] = dataclasses.field(default_factory=list)


def _accumulate(grads: dict[torch.Tensor, torch.Tensor], tensors: list[torch.Tensor], values: list[Any]):
    for tensor, value in zip(tensors, values, strict=True):
        if value is None:
            continue
        previous = grads.get(tensor)
        grads[tensor] = value if previous is None else previous + value


@contextmanager
def entered(region: Region) -> Generator[Region, None, None]:
    """Exits a region at the end of the block, with the error of the block if it raises.

    Args:
        region: The region that a pass entered.

    Yields:
        The region.
    """
    # A region that raises must exit with the error, so that the runtime ends its pass.
    try:
        yield region
    except BaseException as error:
        region.exit(error)
        raise
    region.exit()


class PendingWeights:
    """The weight parts of the regions of a split backward pass, which a later pass runs."""

    def __init__(self, parts: list[PendingWeightBackward | None]):
        """Constructs the ``PendingWeights`` object.

        Args:
            parts: The weight part of each region in the order of the backward pass, or ``None`` for a region without
                one.
        """
        self._parts = parts

    def run(self, binding: ModuleBinding, final: bool):
        """Runs the weight parts region by region and accumulates the weight gradients.

        Args:
            binding: The binding of the module of the stage, which runs the backward pass.
            final: Whether no later pass of the stage writes weight gradients in the step.
        """
        if not self._parts:
            # A stage without regions starts no pass, which would stay open until zero_grad().
            return
        backward = binding.start_backward(final=final)
        for part in self._parts:
            with entered(backward.enter()):
                if part is not None:
                    stage_backward_weight(part)


class RegionGraph:
    """The autograd graph of one forward pass of a stage, cut at the boundaries of its regions.

    Each region has a graph of its own: every differentiable tensor that crosses a boundary became a new leaf, and so
    did every differentiable input of the stage. So a backward pass runs region by region, each inside the matching
    region of a ``BackwardPass``. A backward pass consumes the graph.
    """

    def __init__(self, inputs: StageInputs, leading: list[Segment], regions: list[RegionSegments]):
        """Constructs the ``RegionGraph`` object.

        Args:
            inputs: The inputs of the forward pass.
            leading: The segments outside every region before the first region, in forward order.
            regions: The regions of the forward pass with the segments after each, in order.
        """
        self._inputs = inputs
        self._leading = leading
        self._regions = regions

    @property
    def inputs(self) -> StageInputs:
        """The inputs of the forward pass."""
        return self._inputs

    def _seed(self, seed: "BackwardSeed[Any]") -> dict[torch.Tensor, Any]:
        grads: dict[torch.Tensor, Any] = {}
        match seed:
            case BackwardSeedLoss():
                # The loss reads only the outputs, which are leaves, so its backward pass leaves every region alone.
                segments = [
                    *self._leading,
                    *(segment for part in self._regions for segment in (part.region, *part.after)),
                ]
                leaves = [*self._inputs.leaves, *(cut.leaf for segment in segments for cut in segment.cuts)]
                _accumulate(grads, leaves, stage_backward_full([seed.loss], None, leaves))
            case BackwardSeedTransfer():
                # Every leaf of a stage transfer is a tensor.
                outputs = cast(list[torch.Tensor], pytree.tree_leaves(seed.outputs))
                output_grads = cast(list[torch.Tensor], pytree.tree_leaves(seed.output_grads))
                seeded = [
                    (output, grad) for output, grad in zip(outputs, output_grads, strict=True) if output.requires_grad
                ]
                _accumulate(grads, [output for output, _ in seeded], [grad for _, grad in seeded])
            case _:
                raise ValueError(f"Unknown backward seed type ({type(seed).__name__}).")
        return grads

    @staticmethod
    def _backward_segment(
        segment: Segment, grads: dict[torch.Tensor, Any], region: Region | None
    ) -> PendingWeightBackward | None:
        seeded = [(cut.output, grads.pop(cut.leaf)) for cut in segment.cuts if cut.leaf in grads]
        inputs = segment.reads
        # The segments before this one do not read its leaves, so they go with its outputs.
        segment.cuts, segment.reads = [], []
        if not seeded:
            return None
        outputs, output_grads = [output for output, _ in seeded], [grad for _, grad in seeded]
        pending = None
        if region is None:
            input_grads = stage_backward_full(outputs, output_grads, inputs)
        else:
            # The modules hold the unsharded weights of the region only inside it.
            input_grads, pending = stage_backward_input(outputs, output_grads, inputs, region.unsharded_parameters)
        _accumulate(grads, inputs, input_grads)
        return pending

    def _backward_outside(self, segments: list[Segment], grads: dict[torch.Tensor, Any]):
        # A segment outside every region reads no weights, so its input part is its whole backward pass.
        for segment in reversed(segments):
            self._backward_segment(segment, grads, None)

    def _backward(
        self, binding: ModuleBinding, seed: "BackwardSeed[Any]", split: bool, final: bool
    ) -> tuple[list[torch.Tensor | None], list[PendingWeightBackward | None]]:
        grads: dict[torch.Tensor, Any] = {}
        if not self._regions:
            # A stage without regions reads no parameters, so its backward pass needs no pass of the runtime.
            grads.update(self._seed(seed))
            self._backward_outside(self._leading, grads)
            return self._inputs.grads(grads), []
        # The input pass of a split backward pass writes no weight gradients.
        backward = binding.start_backward_input() if split else binding.start_backward(final=final)
        parts = []
        for part in reversed(self._regions):
            with entered(backward.enter()) as region:
                if part is self._regions[-1]:
                    # The seed reads no weights either, so it runs inside the first region of the pass.
                    grads.update(self._seed(seed))
                self._backward_outside(part.after, grads)
                parts.append(self._backward_segment(part.region, grads, region if split else None))
                if part is self._regions[0]:
                    self._backward_outside(self._leading, grads)
        return self._inputs.grads(grads), parts

    def backward_full(
        self, binding: ModuleBinding, seed: "BackwardSeed[Any]", final: bool
    ) -> list[torch.Tensor | None]:
        """Runs a full backward pass region by region and accumulates the weight gradients.

        Args:
            binding: The binding of the module of the stage, which runs the backward pass.
            seed: Where the backward pass starts: the loss, or the outputs of the stage and their gradients.
            final: Whether no later pass of the stage writes weight gradients in the step.

        Returns:
            The gradients of the inputs of the stage, as ``StageInputs.grads()`` returns them.
        """
        input_grads, _ = self._backward(binding, seed, split=False, final=final)
        return input_grads

    def backward_input(
        self, binding: ModuleBinding, seed: "BackwardSeed[Any]"
    ) -> tuple[list[torch.Tensor | None], PendingWeights]:
        """Runs the input part of a split backward pass region by region.

        Args:
            binding: The binding of the module of the stage, which runs a backward pass that writes no weight
                gradients.
            seed: Where the backward pass starts: the loss, or the outputs of the stage and their gradients.

        Returns:
            The gradients of the inputs of the stage, as ``StageInputs.grads()`` returns them, and the weight parts of
            the regions.
        """
        input_grads, parts = self._backward(binding, seed, split=True, final=False)
        return input_grads, PendingWeights(parts)
