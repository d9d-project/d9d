import dataclasses
from typing import Any

from torch.distributed.checkpoint.stateful import Stateful

from d9d.data import DevicePackStream
from d9d.dist_context import DistributedContext
from d9d.metric.catalogue.container import ComposeMetric
from d9d.optim import LRSchedulerProtocol, OptimizerProtocol
from d9d.rng import SeedScope

from .component import (
    GradientAccumulator,
    GradientClipper,
    InferenceTaskOperator,
    JobLogger,
    JobProfiler,
    JobSchedule,
    ManualGarbageCollector,
    ModelStageExporter,
    ParameterBinding,
    StateCheckpointer,
    TimeoutManager,
    TrackedModules,
    TrainTaskOperator,
)
from .control import InferenceTask, TrainTask
from .event import EventBus


@dataclasses.dataclass(kw_only=True)
class JobState(Stateful):
    """Base container for the state of a distributed execution job.

    It holds the components shared by the training and inference loops. It implements ``Stateful``,
    so its components can be checkpointed.

    Attributes:
        dist_context: The distributed context.
        seed_scope: The root seed scope of the job.
        schedule: Component for tracking the current global step and total steps.
        garbage_collector: Component for manual control of Python garbage collection.
        checkpointer: Component responsible for saving and loading execution states.
        profiler: Component for performance profiling.
        tracked_modules: Container holding the model (or model parts) being executed.
        parameter_binding: The parameter binding of the model stages, whose bound parameters the passes run on.
        microbatch_pack_stream: The microbatch pack stream feeding the loop.
        timeout_manager: Component for checking and refreshing distributed timeouts.
    """

    dist_context: DistributedContext
    seed_scope: SeedScope

    schedule: JobSchedule
    garbage_collector: ManualGarbageCollector
    checkpointer: StateCheckpointer
    profiler: JobProfiler

    tracked_modules: TrackedModules
    parameter_binding: ParameterBinding

    microbatch_pack_stream: DevicePackStream

    timeout_manager: TimeoutManager

    def state_dict(self) -> dict[str, Any]:
        return {
            "schedule": self.schedule.state_dict(),
            "tracked_modules": self.tracked_modules.state_dict(),
            "microbatch_pack_stream": self.microbatch_pack_stream.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.schedule.load_state_dict(state_dict["schedule"])
        self.tracked_modules.load_state_dict(state_dict["tracked_modules"])
        self.microbatch_pack_stream.load_state_dict(state_dict["microbatch_pack_stream"])


@dataclasses.dataclass(kw_only=True)
class TrainJobState(JobState):
    """Container for the state of a training job.

    Extends ``JobState`` with training components, such as the optimizer and the gradient accumulator.

    Attributes:
        task: The specific training task logic definition.
        gradient_accumulator: The gradient accumulation of the step.
        metrics: Container for aggregating training metrics.
        task_operator: Executor for running forward and backward passes.
        logger: Component for logging metrics and system status.
        optimizer: The optimizer instance updating model parameters.
        lr_scheduler: The scheduler adjusting the learning rate.
        gradient_clipper: Component for clipping gradient norms.
        exporter: Component for exporting the final model artifacts.
        event_bus: The event bus for this training job.
    """

    task: TrainTask
    gradient_accumulator: GradientAccumulator
    metrics: ComposeMetric
    task_operator: TrainTaskOperator

    logger: JobLogger

    optimizer: OptimizerProtocol
    lr_scheduler: LRSchedulerProtocol
    gradient_clipper: GradientClipper
    exporter: ModelStageExporter
    event_bus: EventBus

    def state_dict(self) -> dict[str, Any]:
        return {
            **super().state_dict(),
            "logger": self.logger.state_dict(),
            "task": self.task.state_dict(),
            "metrics": self.metrics.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)

        self.logger.load_state_dict(state_dict["logger"])
        self.task.load_state_dict(state_dict["task"])
        self.metrics.load_state_dict(state_dict["metrics"])
        self.optimizer.load_state_dict(state_dict["optimizer"])
        self.lr_scheduler.load_state_dict(state_dict["lr_scheduler"])


@dataclasses.dataclass(kw_only=True)
class InferenceJobState(JobState):
    """Container for the state of an inference job.

    Attributes:
        task: The specific inference task logic definition.
        task_operator: Executor for running forward passes.
        event_bus: The event bus for this inference job.
    """

    task: InferenceTask
    task_operator: InferenceTaskOperator
    event_bus: EventBus

    def state_dict(self) -> dict[str, Any]:
        return {
            **super().state_dict(),
            "task": self.task.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self.task.load_state_dict(state_dict["task"])
