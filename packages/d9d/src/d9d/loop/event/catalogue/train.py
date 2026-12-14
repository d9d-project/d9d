"""Events of the training loop."""

import dataclasses

from d9d.optim import LRSchedulerProtocol, OptimizerProtocol
from d9d.tracker import TrackerWriter

from ...sleep import SleepTag
from ..core import Event
from .common import (
    EventCheckpointSaveContext,
    EventConfigurationStartedContext,
    EventDataStreamReadyContext,
    EventModelStagesReadyContext,
    EventStepContext,
)


@dataclasses.dataclass(kw_only=True)
class EventOptimizerReadyContext:
    """Context provided when the optimizer has been instantiated.

    Attributes:
        optimizer: The optimizer instance wrapping the model parameters.
    """

    optimizer: OptimizerProtocol


@dataclasses.dataclass(kw_only=True)
class EventLRSchedulerReadyContext:
    """Context provided when the learning rate scheduler has been instantiated.

    Attributes:
        lr_scheduler: The learning rate scheduler instance.
    """

    lr_scheduler: LRSchedulerProtocol


@dataclasses.dataclass(kw_only=True)
class EventTrainReadyContext:
    """Context provided when training is fully ready to begin and the checkpoint is loaded.

    Attributes:
        writer: The writer that logs values, including GPU tensors, to the experiment tracker at the current step.
    """

    writer: TrackerWriter


@dataclasses.dataclass(kw_only=True)
class EventTrainFinishedContext:
    """Context provided when the entire training loop has completed successfully."""


@dataclasses.dataclass(kw_only=True)
class EventSleepContext:
    """Context provided for a sleep or wake lifecycle transition.

    Attributes:
        tags: The set of subsystem tags involved in this transition.
    """

    tags: frozenset[SleepTag]


# Configuration Events

EVENT_TRAIN_CONFIG_STARTED = Event[EventConfigurationStartedContext](id="train.configuration.start")
"""Triggered when the training configuration process begins. Provides access to the distributed context."""

EVENT_TRAIN_DATA_STREAM_READY = Event[EventDataStreamReadyContext](id="train.configuration.data_stream")
"""Triggered when the training microbatch pack stream has been fully initialized."""

EVENT_TRAIN_MODEL_STAGES_READY = Event[EventModelStagesReadyContext](id="train.configuration.model_stages")
"""Triggered when the model stages are initialized and parallelized."""

EVENT_TRAIN_OPTIMIZER_READY = Event[EventOptimizerReadyContext](id="train.configuration.optimizer")
"""Triggered when the optimizer has been built and is ready for use."""

EVENT_TRAIN_LR_SCHEDULER_READY = Event[EventLRSchedulerReadyContext](id="train.configuration.lr_scheduler")
"""Triggered when the learning rate scheduler has been configured."""


# Runtime Events

EVENT_TRAIN_READY = Event[EventTrainReadyContext](id="train.ready")
"""Triggered right before the main loop starts, after configuration is complete and checkpoints are loaded."""

EVENT_TRAIN_STEP_PRE = Event[EventStepContext](id="train.step.pre")
"""Triggered at the start of a training step."""

EVENT_TRAIN_STEP_POST = Event[EventStepContext](id="train.step.post")
"""Triggered at the end of a training step, after all its work except checkpointing."""

EVENT_TRAIN_FORWARD_BACKWARD_PRE = Event[EventStepContext](id="train.forward_backward.pre")
"""Triggered immediately before the sequence of forward and backward passes begins."""

EVENT_TRAIN_FORWARD_BACKWARD_POST = Event[EventStepContext](id="train.forward_backward.post")
"""Triggered immediately after all forward and backward passes for the current step have finished."""

EVENT_TRAIN_OPTIMIZER_STEP_PRE = Event[EventStepContext](id="train.optimizer_step.pre")
"""Triggered right before the optimizer updates the model parameters, after gradients are scaled and clipped."""

EVENT_TRAIN_OPTIMIZER_STEP_POST = Event[EventStepContext](id="train.optimizer_step.post")
"""Triggered immediately after the optimizer has updated the model parameters but before gradients are zeroed."""

EVENT_TRAIN_FINISHED = Event[EventTrainFinishedContext](id="train.finished")
"""Triggered when the entire training execution loop finishes successfully."""


# Sleep / Wake Events

EVENT_TRAIN_SLEEP_PRE = Event[EventSleepContext](id="train.sleep.pre")
"""Triggered before any subsystem is offloaded. The training state is still fully resident on GPU."""

EVENT_TRAIN_SLEEP_POST = Event[EventSleepContext](id="train.sleep.post")
"""Triggered after every selected subsystem has been offloaded and the device cache has been emptied."""

EVENT_TRAIN_WAKE_PRE = Event[EventSleepContext](id="train.wake.pre")
"""Triggered before any subsystem is restored to GPU."""

EVENT_TRAIN_WAKE_POST = Event[EventSleepContext](id="train.wake.post")
"""Triggered after every selected subsystem has been restored to GPU."""


# Checkpoint Events

EVENT_TRAIN_CHECKPOINT_SAVE_PRE = Event[EventCheckpointSaveContext](id="train.checkpoint_save.pre")
"""Triggered on every rank before a checkpoint is saved and before the oldest checkpoints are deleted."""

EVENT_TRAIN_CHECKPOINT_SAVE_POST = Event[EventCheckpointSaveContext](id="train.checkpoint_save.post")
"""Triggered on every rank after all ranks have saved the checkpoint and the oldest checkpoints are deleted."""
