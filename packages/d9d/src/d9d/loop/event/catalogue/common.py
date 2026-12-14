"""Events and event contexts shared by the training and inference loops."""

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from torch import nn

from d9d.data import MicrobatchPackStream
from d9d.dist_context import DistributedContext

from ..core import Event

if TYPE_CHECKING:
    from ...component import JobSchedule


@dataclasses.dataclass(kw_only=True)
class EventStepContext:
    """Context providing step information during iterative execution.

    Attributes:
        schedule: The schedule that tracks the current step and the total number of steps.
    """

    schedule: "JobSchedule"


@dataclasses.dataclass(kw_only=True)
class EventConfigurationStartedContext:
    """Context provided when the loop configuration starts.

    Attributes:
        dist_context: The initialized distributed execution context.
    """

    dist_context: DistributedContext


@dataclasses.dataclass(kw_only=True)
class EventDataStreamReadyContext:
    """Context provided when the microbatch pack stream has been fully initialized.

    Attributes:
        stream: The microbatch pack stream instance.
    """

    stream: MicrobatchPackStream


@dataclasses.dataclass(kw_only=True)
class EventModelStagesReadyContext:
    """Context provided when the model stages are initialized and parallelized.

    Attributes:
        modules: The model stages of this rank, keyed by the global index of their pipeline stage.
    """

    modules: dict[int, nn.Module]


@dataclasses.dataclass(kw_only=True)
class EventCheckpointSaveContext:
    """Context provided around the save of a checkpoint.

    Attributes:
        path: The directory of the checkpoint, ``<save_dir>/save-<step>`` or ``<save_dir>/<run.name>/save-<step>``.
        step: The number of completed steps that the checkpoint holds.
    """

    path: Path
    step: int


EVENT_CHECKPOINT_SAVE_PRE = Event[EventCheckpointSaveContext](id="checkpoint_save.pre")
"""Triggered on every rank before a checkpoint is saved and before the oldest checkpoints are deleted."""

EVENT_CHECKPOINT_SAVE_POST = Event[EventCheckpointSaveContext](id="checkpoint_save.post")
"""Triggered on every rank after all ranks have saved the checkpoint and the oldest checkpoints are deleted."""
