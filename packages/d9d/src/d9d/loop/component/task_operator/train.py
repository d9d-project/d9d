import typing
from contextlib import AbstractContextManager

import torch
from d9d_pytree import PyTree
from torch.profiler import record_function

from d9d.data import MicrobatchPack
from d9d.dist_context import BASE_DOMAIN, BaseDim, DistributedContext
from d9d.metric.catalogue.container import ComposeMetric
from d9d.pipelining.api import PipelineComputeKind, PipelineStepHandler
from d9d.pipelining.factory import PipelineScheduleInfo
from d9d.rng import fork_rng_child

from ...control import ComputeLossContext, TrainTask, UpdateMetricsContext
from ..gradient_accumulator import GradientAccumulator
from ..job_schedule import JobSchedule
from ..parameter_binding import ParameterBinding
from ..pipeline_state import PipelineStateHandler
from .common import build_pipeline_microbatch_inputs

TBatch = typing.TypeVar("TBatch", bound=PyTree)
TPipelineInput = typing.TypeVar("TPipelineInput")
TSharedInput = typing.TypeVar("TSharedInput")
TPipelineOutput = typing.TypeVar("TPipelineOutput")
TState = typing.TypeVar("TState", bound=PyTree)


class TrainStepHandler(PipelineStepHandler[TPipelineOutput], typing.Generic[TPipelineOutput, TState]):
    """The step handler that computes and accumulates the training loss for each microbatch of a step.

    It bridges the raw outputs of the model pipeline and the user-defined training task.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        state: PipelineStateHandler[TState],
        task: TrainTask[typing.Any, typing.Any, typing.Any, TPipelineOutput, TState],
        schedule: JobSchedule,
        gradient_accumulator: GradientAccumulator,
        metrics: ComposeMetric,
    ):
        """Constructs the ``TrainStepHandler`` object.

        Args:
            dist_context: The distributed context.
            state: Handler for the per-microbatch pipeline state.
            task: The user-defined training task containing loss computation logic.
            schedule: The job schedule that tracks the current step.
            gradient_accumulator: The gradient accumulator, which receives the loss of each microbatch.
            metrics: Metric collection updated per microbatch.
        """
        self._cp_rank = dist_context.coordinate(BASE_DOMAIN, BaseDim.CP)
        self._state = state
        self._task = task
        self._schedule = schedule
        self._gradient_accumulator = gradient_accumulator
        self._metrics = metrics

    def compute_context(
        self, kind: PipelineComputeKind, stage_idx: int, microbatch_idx: int
    ) -> AbstractContextManager[None]:
        # The model compute of the cp ranks works on other parts of the same samples, so it needs other numbers.
        return fork_rng_child("cp", self._cp_rank, kind.value, stage_idx, microbatch_idx)

    def process_outputs(self, outputs: TPipelineOutput, microbatch_idx: int) -> torch.Tensor:
        """Computes the weighted loss for a microbatch and accumulates its loss/weight and metrics.

        Args:
            outputs: The ``PipelineOutput`` produced by the last stage.
            microbatch_idx: Index of the current microbatch within the step's pack.

        Returns:
            The calculated loss multiplied by its weight.
        """
        with self._state.scope(microbatch_idx) as state:
            with record_function("Compute Loss"), fork_rng_child("compute_loss", microbatch_idx):
                computation = self._task.compute_loss(
                    ComputeLossContext(pipeline_results=outputs, state=state, schedule=self._schedule)
                )

            loss = computation.loss
            loss_weight = computation.loss_weight
            if loss_weight is None:
                loss_weight = torch.ones_like(loss)

            self._gradient_accumulator.add_loss_with_weight(loss.detach(), loss_weight.detach())
            with record_function("Update Metrics"), fork_rng_child("update_metrics", microbatch_idx):
                self._task.update_metrics(UpdateMetricsContext(state=state, metrics=self._metrics.children))

        return loss * loss_weight


class TrainTaskOperator(typing.Generic[TBatch, TPipelineInput, TSharedInput, TPipelineOutput, TState]):
    """Operator that orchestrates the forward and backward passes for a training task over one pack.

    It builds the per-microbatch inputs, reconfigures the pipeline schedule for the pack length, and
    drives execution. Loss/weight and metrics accumulate per microbatch through the step handler.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        task: TrainTask[TBatch, TPipelineInput, TSharedInput, TPipelineOutput, TState],
        pipeline: PipelineScheduleInfo[TPipelineInput, TSharedInput, TPipelineOutput],
        pipeline_state: PipelineStateHandler[TState],
        parameter_binding: ParameterBinding,
        gradient_accumulator: GradientAccumulator,
        job_schedule: JobSchedule,
        metrics: ComposeMetric,
    ):
        """Constructs the ``TrainTaskOperator`` object.

        Args:
            dist_context: The distributed context.
            task: The user-defined training task logic.
            pipeline: Information about the pipeline schedule.
            pipeline_state: Handler for transient per-microbatch state during the step.
            parameter_binding: The parameter binding, whose bound parameters the schedule runs its passes on.
            gradient_accumulator: The gradient accumulator, which receives the loss of each microbatch.
            job_schedule: The job schedule that tracks the current step.
            metrics: Metric collection updated per microbatch.
        """
        self._dp_rank = dist_context.coordinate(BASE_DOMAIN, BaseDim.DP)
        self._task = task
        self._pipeline = pipeline
        self._pipeline_state = pipeline_state
        self._parameter_binding = parameter_binding
        self._step_handler = TrainStepHandler(
            dist_context=dist_context,
            state=pipeline_state,
            task=task,
            schedule=job_schedule,
            gradient_accumulator=gradient_accumulator,
            metrics=metrics,
        )

    def forward_backward(self, pack: MicrobatchPack[TBatch]) -> None:
        """Executes the forward and backward passes for one pack of microbatches.

        Args:
            pack: The step's pack of raw microbatches.
        """
        # The dp ranks work on other samples, so the task hooks and the model need other numbers.
        with record_function("Forward & Backward"), fork_rng_child("dp", self._dp_rank):
            try:
                inputs_microbatches, shared_microbatches = build_pipeline_microbatch_inputs(
                    task=self._task, pipeline_state=self._pipeline_state, pack=pack
                )
                self._pipeline.schedule.step(
                    inputs_microbatches=inputs_microbatches,
                    shared_microbatches=shared_microbatches,
                    handler=self._step_handler,
                    parameters=self._parameter_binding.bound,
                )
            finally:
                self._pipeline_state.reset()
