from typing import Generic

from torch import nn

from d9d.parallel.runtime import ModuleBinding
from d9d.pipelining.api import TPipelineInput, TPipelineOutput, TSharedInput, TStageTransfer

from .region_forward import StageForward, run_forward


class ForwardComputeHandler(Generic[TPipelineInput, TStageTransfer, TSharedInput, TPipelineOutput]):
    """Forward pass handler for a pipeline stage module.

    It caches the inputs and outputs of each microbatch for the backward pass.
    """

    def __init__(self, stage_index: int, module: nn.Module):
        """Constructs the ``ForwardComputeHandler`` object.

        Args:
            stage_index: Logical index of the stage.
            module: The module that runs this stage.
        """
        self._stage_idx = stage_index
        self._module = module

        self._cache: dict[int, StageForward] = {}

    def run(
        self,
        microbatch_index: int,
        inputs: TPipelineInput | TStageTransfer,
        shared: TSharedInput,
        binding: ModuleBinding,
    ):
        """Executes the module's forward pass region by region.

        Args:
            microbatch_index: Identifier for the current microbatch.
            inputs: The stage's ``PipelineInput`` (first stage) or incoming ``StageTransfer``.
            shared: The ``SharedInput`` passed to every stage.
            binding: The binding of the module, which runs the forward pass.

        Raises:
            RuntimeError: If the module forward pass raises. The original exception is chained.
        """
        try:
            forward = run_forward(binding, self._module, inputs, shared)
        except Exception as e:
            raise RuntimeError(
                f"The forward pass failed on stage ({self._stage_idx}) for microbatch_index ({microbatch_index})."
            ) from e

        self._cache[microbatch_index] = forward

    def reset(self):
        """Releases the cached forward passes."""
        self._cache.clear()

    def get_outputs(self, microbatch_index: int) -> TStageTransfer | TPipelineOutput:
        """Retrieves cached outputs for a specific microbatch without removing them.

        Args:
            microbatch_index: Identifier for the microbatch.

        Returns:
            The produced transfer/output PyTree.
        """
        return self._cache[microbatch_index].outputs

    def pop(self, microbatch_index: int) -> StageForward:
        """Retrieves and removes the cached forward pass of a microbatch.

        The backward pass calls it.

        Args:
            microbatch_index: Identifier for the microbatch.

        Returns:
            The outputs and the cut autograd graph of the forward pass.
        """
        return self._cache.pop(microbatch_index)
