from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, cast

import d9d_pytree as pytree
import torch
from d9d_pytree import PyTree, ScalarTree
from torch.distributed.checkpoint.stateful import Stateful
from torch.profiler import record_function

from d9d.dist_context import METRIC_DOMAIN, DistributedContext, MetricDim
from d9d.metric import AsyncMetricCollector
from d9d.metric.catalogue.container import ComposeMetric
from d9d.tracker import (
    BaseTracker,
    NullTrackerConfig,
    PendingTrackerWrites,
    RunConfig,
    Scalar,
    TrackerWriter,
    tracker_from_config,
)

from ..config import JobLoggerConfig
from .job_schedule import JobSchedule


def _flatten_pytree_for_metrics(tree: PyTree[torch.Tensor]) -> dict[str, torch.Tensor]:
    flat_dict = {}

    for path_tuple, value in pytree.tree_leaves_with_path(tree):
        flat_key = "/".join(str(segment) for segment in path_tuple)
        # ty infers the leaf type of a PyTree as the whole tree.
        flat_dict[flat_key] = cast(torch.Tensor, value)

    return flat_dict


class JobLogger(Stateful):
    """Logger that sends the loss, the gradient norm and the metrics of a job to the experiment tracker.

    The loss and the gradient norm are logged every step. Metrics are aggregated across ranks and logged periodically.
    The values go to the tracker once the GPU has computed them, so logging does not wait for the GPU.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        config: JobLoggerConfig,
        metrics: ComposeMetric,
        schedule: JobSchedule,
        run_config: RunConfig,
        additional_hparams: ScalarTree,
    ):
        """Constructs the ``JobLogger`` object.

        Args:
            dist_context: The distributed context.
            config: The logging configuration.
            metrics: The metrics to compute and log.
            schedule: The job schedule that tracks the current step.
            run_config: The tracker run configuration.
            additional_hparams: Additional hyperparameters to log for this run.
        """
        self._dist_context = dist_context
        self._config = config
        self._schedule = schedule
        self._run_config = run_config.model_copy(
            deep=True, update={"hparams": {"run": run_config.hparams, "params": additional_hparams}}
        )

        self._tracker = self._build_tracker()
        self._metric_collector = AsyncMetricCollector(metrics)
        self._pending: PendingTrackerWrites | None = None
        self._writer: TrackerWriter | None = None

    def _build_tracker(self) -> BaseTracker:
        if self._dist_context.is_main_process:
            return tracker_from_config(self._config.tracker)
        else:
            return tracker_from_config(NullTrackerConfig())

    @contextmanager
    def new_run(self, context: dict[str, str]) -> Generator[TrackerWriter, None, None]:
        """Opens a new experiment run.

        All values logged in the run are written to the tracker when the block exits. If the block raises, only the
        values that the GPU has already computed are written.

        Args:
            context: The tags attached to every value of the run, e.g. ``{"stage": "train"}``.

        Yields:
            The writer that logs values to the run at the current step.
        """
        with (
            self._tracker.open(self._run_config) as run,
            PendingTrackerWrites(run, max_pending_steps=self._config.max_pending_steps) as pending,
        ):
            self._pending = pending
            self._writer = TrackerWriter(pending, step_source=self._schedule, context=context)
            yield self._writer

    @contextmanager
    def install(self):
        """Binds the async metric collector to the device while the context is open."""
        self._metric_collector.bind()
        try:
            yield
        finally:
            self._metric_collector.unbind()

    def trigger_sync(self):
        """Starts the async aggregation of metrics across ranks if this step logs metrics.

        The communication overlaps with other work until ``log`` is called.
        """
        if not self._schedule.should_do_action(self._config.period_steps, enable_on_last_step_if_periodic=True):
            return

        self._metric_collector.schedule_collection(
            self._dist_context.mesh_for(METRIC_DOMAIN)[MetricDim.PP_DP_CP].get_group()
            if self._dist_context.is_distributed
            else None
        )

    def log(self, loss: torch.Tensor, grad_norm: torch.Tensor):
        """Logs the loss and the gradient norm of the current step and, on logging steps, the metric results.

        The metric results are the ones started by ``trigger_sync``.

        Args:
            loss: The global loss of the current step, as a scalar tensor.
            grad_norm: The global gradient norm of the current step, as a scalar tensor.

        Raises:
            RuntimeError: If no run is open.
        """
        if self._writer is None:
            raise RuntimeError("No tracker run is open. Call log() inside new_run().")

        with record_function("Logging"):
            self._writer.log("loss", Scalar(value=loss))
            self._writer.log("l2_grad_norm_total", Scalar(value=grad_norm))

            if not self._schedule.should_do_action(self._config.period_steps, enable_on_last_step_if_periodic=True):
                return

            results_tree = self._metric_collector.collect_results()
            results_flat = _flatten_pytree_for_metrics(results_tree)

            for name, value in results_flat.items():
                self._writer.log(name, Scalar(value=value))

    def state_dict(self) -> dict[str, Any]:
        # A checkpoint marks the steps that are done, so the tracker must have every value logged before it.
        if self._pending is not None:
            self._pending.flush()
        # Only the main process has a real tracker, so the other ranks save nothing.
        return {
            "tracker": {"main_process": self._tracker.state_dict()} if self._dist_context.is_main_process else {},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._dist_context.is_main_process:
            self._tracker.load_state_dict(state_dict["tracker"]["main_process"])
