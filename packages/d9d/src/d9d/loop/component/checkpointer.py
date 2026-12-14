import logging
import re
import shutil
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.stateful import Stateful
from torch.profiler import record_function

from d9d.dist_context import DistributedContext
from d9d.rng import fork_rng_child

from ..config import CheckpointingConfig
from ..event import Event, EventBus
from ..event.catalogue.common import EventCheckpointSaveContext
from .garbage_collector import ManualGarbageCollector
from .job_schedule import JobSchedule

logger = logging.getLogger(__name__)

_SAVE_RE = re.compile(r"^save-(\d+)$")


def _save_iter_predicate(x: Path) -> int:
    match = _SAVE_RE.fullmatch(x.stem)
    if match is None:
        raise ValueError(f"Malformed checkpoint name ({x.stem}). Expected save-<step>.")
    return int(match.group(1))


class StateCheckpointer:
    """Lifecycle manager for distributed training checkpoints.

    It saves and loads the job state with PyTorch Distributed Checkpoint (DCP). It names checkpoints
    by step, keeps only the latest ones and synchronizes the ranks around each save and load. It triggers
    an event before and after each save.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        schedule: JobSchedule,
        config: CheckpointingConfig,
        gc: ManualGarbageCollector,
        run_name: str | None,
        event_bus: EventBus,
        event_save_pre: Event[EventCheckpointSaveContext],
        event_save_post: Event[EventCheckpointSaveContext],
    ):
        """Constructs the ``StateCheckpointer`` object.

        Args:
            dist_context: The distributed context.
            schedule: The job schedule that tracks the current step.
            config: The checkpointing configuration.
            gc: The garbage collector used to free memory around checkpoint I/O.
            run_name: The run name to append to the save directory. ``None`` uses the save directory as is.
            event_bus: The event bus that triggers the save events.
            event_save_pre: The event to trigger before each save.
            event_save_post: The event to trigger after each save.
        """
        self._dist_context = dist_context
        self._schedule = schedule
        self._gc = gc
        self._event_bus = event_bus
        self._event_save_pre = event_save_pre
        self._event_save_post = event_save_post

        if run_name:
            self._save_dir = config.save_dir / run_name
        else:
            self._save_dir = config.save_dir

        self._config = config

    def _free_memory(self):
        self._gc.collect_forced()
        torch.cuda.empty_cache()

    def _get_sorted_checkpoint_dirs(self) -> list[Path]:
        if not self._save_dir:
            return []

        if not self._save_dir.is_dir():
            return []

        checkpoint_dirs = [x for x in self._save_dir.iterdir() if x.is_dir() and _SAVE_RE.fullmatch(x.stem)]
        checkpoint_dirs = sorted(checkpoint_dirs, key=_save_iter_predicate)
        return checkpoint_dirs

    def _next_checkpoint_id(self) -> Path:
        next_name = f"save-{self._schedule.current_step}"
        return self._save_dir / next_name

    def _purge_old_checkpoints(self):
        if not self._dist_context.is_main_process:
            return
        if not self._config.num_to_keep:
            return

        to_delete = self._get_sorted_checkpoint_dirs()[: -self._config.num_to_keep]

        for delete_dir in to_delete:
            logger.info(f"Purging checkpoint {delete_dir}")
            shutil.rmtree(delete_dir)

    def _checkpoint(self, state: Stateful):
        next_checkpoint_id = self._next_checkpoint_id()
        event_context = EventCheckpointSaveContext(path=next_checkpoint_id, step=self._schedule.current_step)

        # The save runs outside the fork of any step, so fork per step to give the events of each save their own seed.
        with (
            record_function("Checkpoint Save"),
            fork_rng_child("checkpoint", self._schedule.current_step),
            self._event_bus.bounded(self._event_save_pre, self._event_save_post, event_context),
        ):
            logger.info("Freeing up memory before checkpointing")
            self._free_memory()
            logger.info("Waiting for world before saving checkpoint")
            self._dist_context.wait_world()
            logger.info(f"Saving checkpoint {next_checkpoint_id}")

            save_from = {"state": state}
            # Module.state_dict() detaches each parameter, and detaching a DTensor inside inference mode raises.
            with torch.inference_mode(mode=False):
                dcp.save(state_dict=save_from, checkpoint_id=next_checkpoint_id)

            self._purge_old_checkpoints()
            self._free_memory()

            logger.info("Waiting for world after saving checkpoint")
            self._dist_context.wait_world()
            logger.info("Checkpoint successfully saved across the world")

    def checkpoint_if_needed(self, state: Stateful):
        """Saves a checkpoint if the current step matches the configured period or is the last step.

        It triggers the pre-save event before the save. It triggers the post-save event after all ranks have saved
        the checkpoint and the oldest checkpoints are deleted.

        Args:
            state: The ``Stateful`` object to save.
        """
        if self._schedule.should_do_action(
            self._config.period_steps, enable_on_last_step_if_periodic=True, is_post_step_action=True
        ):
            self._checkpoint(state)

    def _last_checkpoint_id(self) -> Path | None:
        checkpoints = self._get_sorted_checkpoint_dirs()
        if len(checkpoints) == 0:
            return None
        return checkpoints[-1]

    def _load(self, state: Stateful):
        last_checkpoint = self._last_checkpoint_id()

        if last_checkpoint is None:
            logger.info("Starting job from scratch")
            return

        logger.info("Waiting for world before loading checkpoint")
        self._dist_context.wait_world()
        logger.info(f"Loading checkpoint {last_checkpoint}")

        load_into = {"state": state}
        # Loading calls state_dict() too, so it must also run outside inference mode.
        with torch.inference_mode(mode=False):
            dcp.load(state_dict=load_into, checkpoint_id=last_checkpoint)
        self._free_memory()

        logger.info("Waiting for world after loading checkpoint")
        self._dist_context.wait_world()
        logger.info("Checkpoint successfully loaded across the world")

    def load_last_checkpoint(self, state: Stateful):
        """Loads the latest checkpoint in the save directory.

        If no checkpoint is found, the state stays unchanged and the job starts from scratch.

        Args:
            state: The ``Stateful`` object to load the checkpoint into.
        """
        self._load(state)
