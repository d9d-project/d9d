import dataclasses
from typing import Generic, cast

import d9d_pytree as pytree
import torch

from d9d.parallel.runtime import BackwardKind, ModuleBinding
from d9d.pipelining.api import TPipelineInput, TStageTransfer

from .regions import RegionGraph


@dataclasses.dataclass(kw_only=True, slots=True)
class _SendableInputGrads:
    """Input gradients ready to send back to the previous stage.

    Attributes:
        leaves: The input gradient tensor leaves, in the stage's input-transfer flatten order.
        treespec: The structure spec that rebuilds the input ``StageTransfer`` from ``leaves``.
    """

    leaves: list[torch.Tensor | None]
    treespec: pytree.PyTreeSpec


@dataclasses.dataclass(kw_only=True, slots=True)
class _DeferredFullBackward:
    """A full backward pass to run at weight time.

    The first stage uses it. It has no previous stage to send input gradients to, so it does not split
    the backward pass.

    Attributes:
        graph: The cut autograd graph of the forward pass.
        outputs: The output tensor leaves to backprop from.
        output_grads: Their gradient leaves, or ``None`` to seed an implicit unit gradient.
    """

    graph: RegionGraph
    outputs: list[torch.Tensor]
    output_grads: list[torch.Tensor] | None


@dataclasses.dataclass(kw_only=True, slots=True)
class _BackwardState:
    """Per-microbatch backward state carried between the backward phases.

    Each field can be ``None`` independently of the other.

    Attributes:
        sendable_grads: The input gradients ready to send upstream, or ``None`` on the first stage
            and after they were sent.
        pending_weight: The weight-gradient work still to run: the graph whose regions keep their weight parts, or a
            deferred full backward pass. ``None`` after a full backward.
    """

    sendable_grads: _SendableInputGrads | None
    pending_weight: RegionGraph | _DeferredFullBackward | None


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

    @staticmethod
    def _seed_leaves(seed: "BackwardSeed[TStageTransfer]") -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        match seed:
            case BackwardSeedLoss():
                return [seed.loss], None
            case BackwardSeedTransfer():
                # Every leaf of a stage transfer is a tensor.
                outputs = cast(list[torch.Tensor], pytree.tree_leaves(seed.outputs))
                return outputs, cast(list[torch.Tensor], pytree.tree_leaves(seed.output_grads))
            case _:
                raise ValueError(f"Unknown backward seed type ({type(seed).__name__}).")

    def _sendable(
        self, inputs: TPipelineInput | TStageTransfer, grads: list[torch.Tensor | None]
    ) -> _SendableInputGrads | None:
        if not self._has_input_peer:
            return None
        return _SendableInputGrads(leaves=grads, treespec=pytree.tree_flatten(inputs)[1])

    def backward_full(
        self,
        microbatch_index: int,
        graph: RegionGraph,
        inputs: TPipelineInput | TStageTransfer,
        seed: "BackwardSeed[TStageTransfer]",
        binding: ModuleBinding,
        kind: BackwardKind,
    ):
        """Performs a full backward pass (both inputs and weights) region by region.

        Args:
            microbatch_index: Identifier for the microbatch.
            graph: The cut autograd graph of the forward pass.
            inputs: The input transfer used in the forward pass.
            seed: The downstream backward seed: the loss on the last stage, the transfer and its
                gradients otherwise.
            binding: The binding of the module, which starts the backward pass.
            kind: The kind of the pass, ``BackwardKind.intermediate`` or ``BackwardKind.final``.

        Raises:
            ValueError: If a backward pass already ran for this microbatch.
        """
        self._require_new(microbatch_index)
        outputs, output_grads = self._seed_leaves(seed)
        input_grads = graph.backward_full(binding.start_backward(kind), outputs, output_grads)
        self._cache[microbatch_index] = _BackwardState(
            sendable_grads=self._sendable(inputs, input_grads), pending_weight=None
        )
        self._release_if_complete(microbatch_index)

    def backward_input(
        self,
        microbatch_index: int,
        graph: RegionGraph,
        inputs: TPipelineInput | TStageTransfer,
        seed: "BackwardSeed[TStageTransfer]",
        binding: ModuleBinding,
    ):
        """Performs a partial backward pass to compute gradients with respect to inputs only.

        A later ``backward_weight`` call for the same microbatch computes the weight gradients.

        Args:
            microbatch_index: Identifier for the microbatch.
            graph: The cut autograd graph of the forward pass.
            inputs: The input transfer used in the forward pass.
            seed: The downstream backward seed: the loss on the last stage, the transfer and its
                gradients otherwise.
            binding: The binding of the module, which starts the backward pass of the kind ``inputs``.

        Raises:
            ValueError: If a backward pass already ran for this microbatch.
        """
        self._require_new(microbatch_index)
        outputs, output_grads = self._seed_leaves(seed)
        input_grads = graph.backward_input(binding.start_backward(BackwardKind.inputs), outputs, output_grads)
        self._cache[microbatch_index] = _BackwardState(
            sendable_grads=self._sendable(inputs, input_grads), pending_weight=graph
        )

    def defer_full(self, microbatch_index: int, graph: RegionGraph, seed: "BackwardSeed[TStageTransfer]"):
        """Keeps a full backward pass for ``backward_weight``, on a stage without input gradients to send.

        Args:
            microbatch_index: Identifier for the microbatch.
            graph: The cut autograd graph of the forward pass.
            seed: The downstream backward seed.

        Raises:
            ValueError: If a backward pass already ran for this microbatch.
        """
        self._require_new(microbatch_index)
        outputs, output_grads = self._seed_leaves(seed)
        self._cache[microbatch_index] = _BackwardState(
            sendable_grads=None,
            pending_weight=_DeferredFullBackward(graph=graph, outputs=outputs, output_grads=output_grads),
        )

    def backward_weight(self, microbatch_index: int, binding: ModuleBinding, kind: BackwardKind):
        """Performs a partial backward pass to accumulate gradients into weights.

        ``backward_input`` or ``defer_full`` must run first for the same microbatch.

        Args:
            microbatch_index: Identifier for the microbatch.
            binding: The binding of the module, which starts the backward pass.
            kind: The kind of the pass, ``BackwardKind.intermediate`` or ``BackwardKind.final``.

        Raises:
            ValueError: If no backward pass ran for this microbatch, or if the weight
                backward already ran.
        """
        if microbatch_index not in self._cache:
            raise ValueError(
                f"Weight backward on stage ({self._stage_idx}) for microbatch_index ({microbatch_index}) "
                "needs a preceding input backward."
            )

        state = self._cache[microbatch_index]
        pending = state.pending_weight

        match pending:
            case _DeferredFullBackward():
                pending.graph.backward_full(binding.start_backward(kind), pending.outputs, pending.output_grads)
            case RegionGraph():
                pending.backward_weight(binding.start_backward(kind))
            case None:
                raise ValueError(
                    f"No weight backward is pending on stage ({self._stage_idx}) for microbatch_index "
                    f"({microbatch_index}): the previous backward pass was a full backward, or the weight backward "
                    "already ran."
                )
            case _:
                raise ValueError(f"Unknown pending weight backward type ({type(pending)}).")

        state.pending_weight = None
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
            ValueError: If no input gradients are ready for sending, or if an input gradient is
                ``None``.
        """
        state = self._cache[microbatch_index]

        sendable = state.sendable_grads
        if sendable is None:
            raise ValueError(
                f"No input gradients to send on stage ({self._stage_idx}) for microbatch_index ({microbatch_index}). "
                "Call backward_full() or backward_input() first."
            )

        for grad_value in sendable.leaves:
            if grad_value is None:
                raise ValueError(
                    f"An input gradient on stage ({self._stage_idx}) for microbatch_index ({microbatch_index}) "
                    "is None and cannot be sent. Every tensor in the incoming StageTransfer must have a "
                    "differentiable path to the stage outputs."
                )

        full_tree = pytree.tree_unflatten(sendable.treespec, sendable.leaves)

        state.sendable_grads = None
        self._release_if_complete(microbatch_index)

        return cast(TStageTransfer, full_tree)
