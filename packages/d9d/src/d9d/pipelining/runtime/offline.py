from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from d9d.parallel.runtime import BackwardKind, ModuleBinding
from d9d.pipelining.api import PipelineComputeKind, PipelineSchedule, PipelineStepHandler
from d9d.pipelining.stage.computations import RegionGraph


class OfflinePipelineExecutor(PipelineSchedule[Any, Any, Any]):
    """Executor that runs the model immediately without pipeline parallelism.

    This schedule treats the model as a single stage. It runs the forward pass, and optionally the
    backward pass, for every microbatch in the pack. It serves runs without pipeline parallelism through
    the pipeline API.
    """

    def __init__(self, model: nn.Module, do_backward: bool):
        """Constructs the ``OfflinePipelineExecutor`` object.

        Args:
            model: The PyTorch module to execute.
            do_backward: Whether to execute the backward pass.
        """
        self._model = model
        self._do_backward = do_backward

    def step(
        self,
        inputs_microbatches: tuple[Any, ...],
        shared_microbatches: tuple[Any, ...],
        handler: PipelineStepHandler[Any],
        bindings: Mapping[int, ModuleBinding],
    ):
        if 0 not in bindings:
            raise ValueError("The bindings miss the stage (0). Pass the binding of the model.")
        binding = bindings[0]
        num_microbatches = len(inputs_microbatches)
        if num_microbatches == 0:
            raise ValueError("Cannot run a pipeline step over an empty pack.")
        if len(shared_microbatches) != num_microbatches:
            raise ValueError(
                f"inputs_microbatches ({num_microbatches}) and shared_microbatches ({len(shared_microbatches)}) "
                "must have the same length."
            )

        for microbatch_idx in range(num_microbatches):
            inputs = inputs_microbatches[microbatch_idx]
            shared = shared_microbatches[microbatch_idx]

            graph = RegionGraph(inputs)
            with handler.compute_context(PipelineComputeKind.forward, 0, microbatch_idx):
                forward = binding.start_forward()
                try:
                    result = graph.forward(forward, self._model, shared)
                except BaseException as error:
                    forward.finish(error)
                    raise
                forward.finish()
            processing_result = handler.process_outputs(result, microbatch_idx)

            if self._do_backward:
                if not isinstance(processing_result, torch.Tensor):
                    raise ValueError(
                        f"The result of process_outputs() ({type(processing_result).__name__}) must be a loss tensor."
                    )
                # Drop the outputs before the backward pass to lower peak memory.
                del result
                # The backward pass of the last microbatch is the last one of the step.
                kind = BackwardKind.final if microbatch_idx == num_microbatches - 1 else BackwardKind.intermediate
                with handler.compute_context(PipelineComputeKind.backward, 0, microbatch_idx):
                    input_grads = graph.backward_full(binding.start_backward(kind), [processing_result], None)
                    # Without pipeline parallelism, the inputs get their gradients as in an ordinary backward pass.
                    graph.backward_into_inputs(input_grads)
