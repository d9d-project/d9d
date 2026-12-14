"""Events of the inference loop."""

import dataclasses

from ..core import Event
from .common import (
    EventCheckpointSaveContext,
    EventConfigurationStartedContext,
    EventDataStreamReadyContext,
    EventModelStagesReadyContext,
    EventStepContext,
)


@dataclasses.dataclass(kw_only=True)
class EventInferenceReadyContext:
    """Context provided when inference is fully ready to begin and the checkpoint is loaded."""


@dataclasses.dataclass(kw_only=True)
class EventInferenceFinishedContext:
    """Context provided when the entire inference loop has completed successfully."""


# Configuration Events

EVENT_INFERENCE_CONFIG_STARTED = Event[EventConfigurationStartedContext](id="inference.configuration.start")
"""Triggered when the inference configuration process begins. Provides access to the distributed context."""

EVENT_INFERENCE_DATA_STREAM_READY = Event[EventDataStreamReadyContext](id="inference.configuration.data_stream")
"""Triggered when the inference microbatch pack stream has been fully initialized."""

EVENT_INFERENCE_MODEL_STAGES_READY = Event[EventModelStagesReadyContext](id="inference.configuration.model_stages")
"""Triggered when the model stages are initialized for inference."""


# Runtime Events

EVENT_INFERENCE_READY = Event[EventInferenceReadyContext](id="inference.ready")
"""Triggered right before the main inference loop starts, after configuration is complete and checkpoints are loaded."""

EVENT_INFERENCE_STEP_PRE = Event[EventStepContext](id="inference.step.pre")
"""Triggered at the start of an inference step."""

EVENT_INFERENCE_STEP_POST = Event[EventStepContext](id="inference.step.post")
"""Triggered at the end of an inference step, before checkpointing."""

EVENT_INFERENCE_FORWARD_PRE = Event[EventStepContext](id="inference.forward.pre")
"""Triggered immediately before the forward pass sequence begins."""

EVENT_INFERENCE_FORWARD_POST = Event[EventStepContext](id="inference.forward.post")
"""Triggered immediately after the forward pass sequence for the current step has finished."""

EVENT_INFERENCE_FINISHED = Event[EventInferenceFinishedContext](id="inference.finished")
"""Triggered when the entire inference execution loop finishes successfully."""


# Checkpoint Events

EVENT_INFERENCE_CHECKPOINT_SAVE_PRE = Event[EventCheckpointSaveContext](id="inference.checkpoint_save.pre")
"""Triggered on every rank before a checkpoint is saved and before the oldest checkpoints are deleted."""

EVENT_INFERENCE_CHECKPOINT_SAVE_POST = Event[EventCheckpointSaveContext](id="inference.checkpoint_save.post")
"""Triggered on every rank after all ranks have saved the checkpoint and the oldest checkpoints are deleted."""
