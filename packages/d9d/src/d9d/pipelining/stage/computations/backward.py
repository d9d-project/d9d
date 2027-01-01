import dataclasses
from typing import Any, Generic, cast

import torch

from d9d.parallel.runtime import ModuleBinding
from d9d.pipelining.api import TPipelineInput, TStageTransfer

from .graph import BackwardSeed, PendingWeights, RegionGraph


@dataclasses.dataclass(kw_only=True, slots=True)
class _SendableInputGrads:
    """Input gradients ready to send back to the previous stage.

    Attributes:
        tree: The input gradients, shaped like the input ``StageTransfer`` of the stage.
    """

    tree: Any


@dataclasses.dataclass(kw_only=True, slots=True)
class _DeferredFullBackward:
    """A full backward pass of the first stage, which runs at weight time.

    The first stage sends no input gradients, so it does not split the backward pass. Its inputs come from the task, so
    they get their gradients as in an ordinary backward pass.

    Attributes:
        graph: The cut autograd graph of the forward pass.
        seed: Where the backward pass starts.
    """

    graph: RegionGraph
    seed: BackwardSeed[Any]

    def run(self, binding: ModuleBinding, final: bool):
        """Runs the backward pass and passes the gradients of the inputs on to them.

        Args:
            binding: The binding of the module of the stage, which runs the backward pass.
            final: Whether no later pass of the stage writes weight gradients in the step.
        """
        self.graph.inputs.backward(self.graph.backward_full(binding, self.seed, final=final))


@dataclasses.dataclass(kw_only=True, slots=True)
class _BackwardState:
    """Per-microbatch backward state carried between the backward phases.

    Each field can be ``None`` independently of the other.

    Attributes:
        sendable_grads: The input gradients ready to send upstream, or ``None`` on the first stage
            and after they were sent.
        pending_weight: The weight-gradient work still to run, or ``None`` after a full backward.
    """

    sendable_grads: _SendableInputGrads | None
    pending_weight: PendingWeights | _DeferredFullBackward | None


class BackwardComputeHandler(Generic[TPipelineInput, TStageTransfer]):
    """Backward pass handler for a pipeline stage.

    It runs the backward pass region by region, and can split it into an input-gradient and a weight-gradient phase,
    as Zero Bubble schedules require.
    """

    def __init__(self, stage_index: int, has_input_peer: bool):
        """Constructs the ``BackwardComputeHandler`` object.

        Args:
            stage_index: Logical index of the stage (used only in diagnostics).
            has_input_peer: Whether this stage has a previous stage to send input gradients to.
        """
        self._stage_idx = stage_index
        self._has_input_peer = has_input_peer

        self._cache: dict[int, _BackwardState] = {}

    def _release_if_complete(self, microbatch_index: int):
        state = self._cache[microbatch_index]
        if state.sendable_grads is None and state.pending_weight is None:
            del self._cache[microbatch_index]

    def _require_new(self, microbatch_index: int):
        if microbatch_index in self._cache:
            raise ValueError(
                f"A backward pass already ran on stage ({self._stage_idx}) for microbatch_index ({microbatch_index})."
            )

    def _route_input_grads(
        self, microbatch_index: int, graph: RegionGraph, grads: list[torch.Tensor | None]
    ) -> _SendableInputGrads | None:
        if not self._has_input_peer:
            # The inputs of the first stage come from the task, so they get their gradients as in an ordinary backward
            # pass.
            graph.inputs.backward(grads)
            return None
        if any(grad is None for grad in grads):
            raise ValueError(
                f"An input gradient on stage ({self._stage_idx}) for microbatch_index ({microbatch_index}) is None and "
                "cannot be sent. Every tensor in the incoming StageTransfer must have a differentiable path to the "
                "stage outputs."
            )
        # The tree holds only the gradients, so the inputs of the stage do not stay until the send.
        return _SendableInputGrads(tree=graph.inputs.grads_tree(grads))

    def backward_full(
        self,
        microbatch_index: int,
        graph: RegionGraph,
        seed: BackwardSeed[TStageTransfer],
        binding: ModuleBinding,
        final: bool,
    ):
        """Performs a full backward pass (both inputs and weights) region by region.

        Args:
            microbatch_index: Identifier for the microbatch.
            graph: The cut autograd graph of the forward pass.
            seed: The downstream backward seed: the loss on the last stage, the transfer and its
                gradients otherwise.
            binding: The binding of the module, which runs the backward pass.
            final: Whether no later pass of the stage writes weight gradients in the step.

        Raises:
            ValueError: If a backward pass already ran for this microbatch, or if an input gradient to send is
                ``None``.
        """
        self._require_new(microbatch_index)
        input_grads = graph.backward_full(binding, seed, final=final)
        self._cache[microbatch_index] = _BackwardState(
            sendable_grads=self._route_input_grads(microbatch_index, graph, input_grads), pending_weight=None
        )
        self._release_if_complete(microbatch_index)

    def backward_input(
        self,
        microbatch_index: int,
        graph: RegionGraph,
        seed: BackwardSeed[TStageTransfer],
        binding: ModuleBinding,
    ):
        """Performs the input part of a split backward pass, and keeps the weight part for ``backward_weight()``.

        The first stage sends no input gradients, so it keeps its whole backward pass for ``backward_weight()``.

        Args:
            microbatch_index: Identifier for the microbatch.
            graph: The cut autograd graph of the forward pass.
            seed: The downstream backward seed: the loss on the last stage, the transfer and its
                gradients otherwise.
            binding: The binding of the module, which runs a backward pass that writes no weight gradients.

        Raises:
            ValueError: If a backward pass already ran for this microbatch, or if an input gradient to send is
                ``None``.
        """
        self._require_new(microbatch_index)
        if not self._has_input_peer:
            self._cache[microbatch_index] = _BackwardState(
                sendable_grads=None, pending_weight=_DeferredFullBackward(graph=graph, seed=seed)
            )
            return
        input_grads, pending = graph.backward_input(binding, seed)
        self._cache[microbatch_index] = _BackwardState(
            sendable_grads=self._route_input_grads(microbatch_index, graph, input_grads), pending_weight=pending
        )

    def backward_weight(self, microbatch_index: int, binding: ModuleBinding, final: bool):
        """Performs the weight part that ``backward_input()`` kept.

        Args:
            microbatch_index: Identifier for the microbatch.
            binding: The binding of the module, which runs the backward pass.
            final: Whether no later pass of the stage writes weight gradients in the step.

        Raises:
            ValueError: If no input backward pass ran for this microbatch, or if its weight part already ran.
        """
        state = self._cache.get(microbatch_index)
        if state is None or state.pending_weight is None:
            raise ValueError(
                f"No weight backward is pending on stage ({self._stage_idx}) for microbatch_index "
                f"({microbatch_index}). Call backward_input() first, and run the weight backward once."
            )
        pending, state.pending_weight = state.pending_weight, None
        pending.run(binding, final=final)
        self._release_if_complete(microbatch_index)

    def reset(self):
        """Drops the backward state of the microbatches, e.g. after a step that failed between its phases."""
        self._cache.clear()

    def pop_for_sending(self, microbatch_index: int) -> TStageTransfer:
        """Retrieves the calculated input gradients for a microbatch as a transfer PyTree.

        Args:
            microbatch_index: Identifier for the microbatch.

        Returns:
            The input gradients, shaped like the stage's input transfer.

        Raises:
            ValueError: If no input gradients are ready for sending.
        """
        state = self._cache[microbatch_index]

        sendable = state.sendable_grads
        if sendable is None:
            raise ValueError(
                f"No input gradients to send on stage ({self._stage_idx}) for microbatch_index ({microbatch_index}). "
                "Call backward_full() or backward_input() first."
            )

        state.sendable_grads = None
        self._release_if_complete(microbatch_index)

        return cast(TStageTransfer, sendable.tree)
