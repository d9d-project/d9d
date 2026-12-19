import contextlib
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

from tqdm import tqdm

from d9d.data import MicrobatchPack, build_device_pack_stream
from d9d.dist_context import BASE_DOMAIN, DATA_SHARD_DIMS, BaseDim, DistributedContext, build_dist_logger
from d9d.metric.catalogue.container import ComposeMetric
from d9d.parallel.runtime import GradientBuckets, ParameterRuntime
from d9d.rng import SeedScope, fork_rng, fork_rng_child

from ..component import (
    DataParallelMicrobatchPackStream,
    GradientClipper,
    GradientManager,
    JobLogger,
    JobProfiler,
    JobSchedule,
    ManualGarbageCollector,
    ModelStageExporter,
    ModelStageFactory,
    OptimizerFactory,
    ParameterBinding,
    PipelineStateHandler,
    StateCheckpointer,
    TimeoutManager,
    TrainSleeper,
    TrainTaskOperator,
)
from ..config import TrainerConfig
from ..control import (
    CreateMetricsContext,
    DataProvider,
    FinalizeContext,
    InitializeDataProviderContext,
    LRSchedulerProvider,
    ModelProvider,
    OptimizerProvider,
    RegisterModelEventsContext,
    RegisterTaskEventsContext,
    TrainTaskProvider,
    TrainTaskProviderContext,
)
from ..event import EventBus
from ..event.catalogue.common import (
    EventConfigurationStartedContext,
    EventDataStreamReadyContext,
    EventModelStagesReadyContext,
    EventStepContext,
)
from ..event.catalogue.train import (
    EVENT_TRAIN_CONFIG_STARTED,
    EVENT_TRAIN_DATA_STREAM_READY,
    EVENT_TRAIN_FINISHED,
    EVENT_TRAIN_FORWARD_BACKWARD_POST,
    EVENT_TRAIN_FORWARD_BACKWARD_PRE,
    EVENT_TRAIN_LR_SCHEDULER_READY,
    EVENT_TRAIN_MODEL_STAGES_READY,
    EVENT_TRAIN_OPTIMIZER_READY,
    EVENT_TRAIN_OPTIMIZER_STEP_POST,
    EVENT_TRAIN_OPTIMIZER_STEP_PRE,
    EVENT_TRAIN_READY,
    EVENT_TRAIN_STEP_POST,
    EVENT_TRAIN_STEP_PRE,
    EventLRSchedulerReadyContext,
    EventOptimizerReadyContext,
    EventTrainFinishedContext,
    EventTrainReadyContext,
)
from ..sleep import DEFAULT_SLEEP_TAGS, SleepTag
from ..state import TrainJobState

logger = logging.getLogger(__name__)


class TrainingConfigurator:
    """Configurator that assembles the distributed training environment.

    It combines the distributed context, the ``TrainerConfig`` and the user-defined providers
    into a ``Trainer`` that is ready to run the training loop.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        parameters: TrainerConfig,
        task_provider: TrainTaskProvider,
        model_provider: ModelProvider,
        data_provider: DataProvider,
        optimizer_provider: OptimizerProvider,
        lr_scheduler_provider: LRSchedulerProvider,
    ):
        """Constructs the ``TrainingConfigurator`` object.

        Args:
            dist_context: The distributed context of the job. The caller owns and closes it.
            parameters: The global configuration object for the trainer.
            task_provider: Factory for creating the training task logic.
            model_provider: Factory for defining and creating model stages.
            data_provider: Factory for building the microbatch pack stream.
            optimizer_provider: Factory for creating the optimizer.
            lr_scheduler_provider: Factory for creating the learning rate scheduler.
        """
        self._dist_context = dist_context
        self._parameters = parameters
        self._task_provider = task_provider
        self._model_provider = model_provider
        self._data_provider = data_provider
        self._optimizer_provider = optimizer_provider
        self._lr_scheduler_provider = lr_scheduler_provider

    def _build_new_training_state(self, dist_context: DistributedContext, seed_scope: SeedScope) -> TrainJobState:
        timeout_manager = TimeoutManager(dist_context=dist_context, config=self._parameters.timeout)
        timeout_manager.set_init()

        with fork_rng_child("task_provider"):
            task = self._task_provider(TrainTaskProviderContext(dist_context=dist_context))

        event_bus = EventBus()
        with fork_rng_child("register_events", "model_provider"):
            self._model_provider.register_events(
                RegisterModelEventsContext(dist_context=dist_context, event_bus=event_bus)
            )
        with fork_rng_child("register_events", "task"):
            task.register_events(RegisterTaskEventsContext(dist_context=dist_context, event_bus=event_bus))

        event_bus.trigger(EVENT_TRAIN_CONFIG_STARTED, EventConfigurationStartedContext(dist_context=dist_context))

        dp_rank = dist_context.coordinate(BASE_DOMAIN, BaseDim.DP)
        data_seed_scope = seed_scope.child("data")
        with fork_rng_child("data_provider"):
            microbatch_pack_stream = self._data_provider(
                InitializeDataProviderContext(
                    dist_context=dist_context,
                    seed_scope=data_seed_scope,
                    shard_seed_scope=data_seed_scope.child("dp", dp_rank),
                )
            )
        event_bus.trigger(EVENT_TRAIN_DATA_STREAM_READY, EventDataStreamReadyContext(stream=microbatch_pack_stream))

        checkpointable_stream = DataParallelMicrobatchPackStream(
            dist_context=dist_context,
            inner=microbatch_pack_stream,
        )

        device_pack_stream = build_device_pack_stream(
            stream=checkpointable_stream,
            device=dist_context.current_device,
            prefetch_factor=self._parameters.data_prefetch.prefetch_factor,
        )

        schedule = JobSchedule(
            config=self._parameters.schedule,
            stream=checkpointable_stream,
        )

        pipeline_state_handler = PipelineStateHandler()

        parameter_runtime = ParameterRuntime(
            gather_dims=DATA_SHARD_DIMS,
            gradients=GradientBuckets(local_size_mib=self._parameters.gradient_manager.bucket_size_mib),
        )
        pipeline_schedule, modules = ModelStageFactory(
            model_provider=self._model_provider,
            dist_context=dist_context,
            config_model=self._parameters.model_stage_factory,
            config_pipelining=self._parameters.pipelining,
            parameter_runtime=parameter_runtime,
        ).build_pipeline_and_modules()
        event_bus.trigger(EVENT_TRAIN_MODEL_STAGES_READY, EventModelStagesReadyContext(modules=modules.modules))
        parameter_binding = ParameterBinding(runtime=parameter_runtime, tracked_modules=modules)

        with fork_rng_child("create_metrics"):
            metrics = ComposeMetric(task.create_metrics(CreateMetricsContext()).metrics)

        gradient_manager = GradientManager(
            dist_context=dist_context,
            tracked_modules=modules,
            binding=parameter_binding,
            config=self._parameters.gradient_manager,
        )

        task_operator = TrainTaskOperator(
            dist_context=dist_context,
            task=task,
            pipeline=pipeline_schedule,
            pipeline_state=pipeline_state_handler,
            parameter_binding=parameter_binding,
            gradient_manager=gradient_manager,
            job_schedule=schedule,
            metrics=metrics,
        )

        grad_clipper = GradientClipper(
            dist_context=dist_context,
            tracked_modules=modules,
            config=self._parameters.gradient_clipping,
        )

        optimizer, scheduler = OptimizerFactory(
            dist_context=dist_context,
            tracked_modules=modules,
            optimizer_provider=self._optimizer_provider,
            schedule=schedule,
            lr_scheduler_provider=self._lr_scheduler_provider,
        ).build_optimizer_and_scheduler()
        event_bus.trigger(EVENT_TRAIN_OPTIMIZER_READY, EventOptimizerReadyContext(optimizer=optimizer))
        event_bus.trigger(EVENT_TRAIN_LR_SCHEDULER_READY, EventLRSchedulerReadyContext(lr_scheduler=scheduler))

        gc = ManualGarbageCollector(config=self._parameters.gc, schedule=schedule)

        checkpointer = StateCheckpointer(
            dist_context=dist_context,
            schedule=schedule,
            config=self._parameters.checkpointing,
            gc=gc,
            run_name=self._parameters.run.name,
            event_bus=event_bus,
        )

        profiler = JobProfiler(dist_context=dist_context, schedule=schedule, config=self._parameters.profiling)

        exporter = ModelStageExporter(model_provider=self._model_provider, dist_context=dist_context, modules=modules)

        job_logger = JobLogger(
            dist_context=dist_context,
            config=self._parameters.logging,
            metrics=metrics,
            schedule=schedule,
            run_config=self._parameters.run,
            additional_hparams={"task": task.dump_hparams(), "model": self._model_provider.dump_hparams()},
        )

        return TrainJobState(
            dist_context=dist_context,
            seed_scope=seed_scope,
            microbatch_pack_stream=device_pack_stream,
            schedule=schedule,
            tracked_modules=modules,
            parameter_binding=parameter_binding,
            garbage_collector=gc,
            checkpointer=checkpointer,
            optimizer=optimizer,
            task=task,
            lr_scheduler=scheduler,
            gradient_clipper=grad_clipper,
            profiler=profiler,
            exporter=exporter,
            metrics=metrics,
            logger=job_logger,
            gradient_manager=gradient_manager,
            timeout_manager=timeout_manager,
            task_operator=task_operator,
            event_bus=event_bus,
        )

    def configure(self) -> "Trainer":
        """Builds all training components and returns a configured ``Trainer``.

        It configures the ``d9d`` logger and builds the model, the optimizer and the data stream. It also
        builds the auxiliary components (logging, profiling, checkpointing).

        Returns:
            A ready-to-use trainer that holds the job state.
        """
        dist_context = self._dist_context
        build_dist_logger(dist_context, level=logging.INFO)
        seed_scope = SeedScope.root(self._parameters.determinism.base_seed)

        with fork_rng(seed_scope.child("configure")):
            state = self._build_new_training_state(dist_context, seed_scope)

        return Trainer(state)


class Trainer:
    """The main execution engine for running a distributed training job.

    This class manages the training loop, lifecycle events, distributed synchronization,
    and periodic side-effects (logging, checkpointing).
    """

    def __init__(self, state: TrainJobState):
        """Constructs the ``Trainer`` object from a pre-built job state.

        Args:
            state: The encapsulated state object containing all initialized
                components (model, optimizer, dist_context, etc.).
        """
        self._state = state
        self._sleeper = TrainSleeper(
            dist_context=state.dist_context,
            tracked_modules=state.tracked_modules,
            optimizer=state.optimizer,
            gradient_manager=state.gradient_manager,
            parameter_binding=state.parameter_binding,
            event_bus=state.event_bus,
        )

    def train(self):
        """Executes the full training workflow.

        Raises:
            RuntimeError: If the data stream ends before ``total_steps``.
        """
        with fork_rng(self._state.seed_scope.child("train")):
            self._train()

    def _train(self):
        self._state.dist_context.wait_world()
        logger.info("Trying to load last checkpoint before doing anything else")
        self._state.checkpointer.load_last_checkpoint(self._state)

        if self._state.schedule.current_step >= self._state.schedule.total_steps:
            logger.info("Training is already complete, nothing to do")
            return

        self._state.dist_context.wait_world()

        step_ctx = EventStepContext(schedule=self._state.schedule)

        with (
            tqdm(
                desc="Training",
                total=self._state.schedule.total_steps,
                disable=not self._state.dist_context.is_local_main_process,
                initial=self._state.schedule.current_step,
            ) as bar,
            self._state.logger.new_run(context={"stage": "train"}) as writer,
            self._state.garbage_collector,
            self._state.profiler.open() as profiler,
            # The gradient manager sets the gradient dtype, which the runtime reads when it binds.
            self._state.gradient_manager.install(),
            self._state.parameter_binding.install(),
            self._state.gradient_clipper.install(),
            self._state.logger.install(),
            contextlib.closing(iter(self._state.microbatch_pack_stream)) as packs,
        ):
            self._state.event_bus.trigger(EVENT_TRAIN_READY, EventTrainReadyContext(writer=writer))

            # docs/concepts/how_d9d_works.md shows a trimmed copy of this loop. Update it when the loop changes.
            while self._state.schedule.current_step < self._state.schedule.total_steps:
                with fork_rng_child("step", self._state.schedule.current_step):
                    self._train_step(packs, step_ctx)
                self._state.schedule.step()

                # Checkpoint after schedule.step(), so the saved step counter includes this step.
                self._state.checkpointer.checkpoint_if_needed(self._state)

                # End the profiled step only now, so that it covers the step post events and the checkpoint.
                if profiler:
                    profiler.step()

                bar.update()

            with fork_rng_child("finalize"):
                self._state.task.finalize(FinalizeContext())
            self._state.event_bus.trigger(EVENT_TRAIN_FINISHED, EventTrainFinishedContext())

    def _train_step(self, packs: Iterator[MicrobatchPack], step_ctx: EventStepContext):
        self._state.event_bus.trigger(EVENT_TRAIN_STEP_PRE, step_ctx)

        device_pack = next(packs, None)
        if device_pack is None:
            raise RuntimeError(
                f"The data stream ended at step ({self._state.schedule.current_step}) "
                f"before total_steps ({self._state.schedule.total_steps}). "
                "Lower total_steps or provide more data."
            )

        with self._state.event_bus.bounded(
            EVENT_TRAIN_FORWARD_BACKWARD_PRE, EVENT_TRAIN_FORWARD_BACKWARD_POST, step_ctx
        ):
            # The parameter runtime overlaps the gradient reductions with compute. The step handler
            # accumulates the loss and its weight per microbatch.
            self._state.task_operator.forward_backward(device_pack)

        # Metrics are complete for this step, so their sync can start and overlap with the work below.
        self._state.logger.trigger_sync()

        self._state.gradient_manager.sync_and_scale()

        # The norm must cover the synced gradients, so clip only after the sync.
        grad_norm = self._state.gradient_clipper.clip()

        # The optimizer does not reduce gradients: the parameter runtime already did.
        with self._state.event_bus.bounded(EVENT_TRAIN_OPTIMIZER_STEP_PRE, EVENT_TRAIN_OPTIMIZER_STEP_POST, step_ctx):
            self._state.optimizer.step()

        self._state.lr_scheduler.step()

        self._state.logger.log(loss=self._state.gradient_manager.compute_global_loss(), grad_norm=grad_norm)

        self._state.gradient_manager.zero_grad()

        self._state.garbage_collector.collect_periodic()

        self._state.timeout_manager.set_periodic()

        self._state.event_bus.trigger(EVENT_TRAIN_STEP_POST, step_ctx)

    def sleep(self, tags: Iterable[SleepTag] = DEFAULT_SLEEP_TAGS) -> None:
        """Releases the GPU-resident training state selected by ``tags`` to host memory.

        This frees the GPU for a colocated workload, such as a rollout engine in colocated RL.
        The call is collective: every rank must invoke it with identical tags. Requesting a tag
        whose subsystem is already offloaded is a no-op.

        Args:
            tags: The subsystems to offload. Defaults to ``SleepTag.TENSOR_STATES``.

        Raises:
            NotImplementedError: If ``SleepTag.COMMS`` is requested. It is not implemented yet.
            RuntimeError: If called during an in-flight gradient accumulation.
        """
        self._sleeper.sleep(tags)

    def wake(self, tags: Iterable[SleepTag] = DEFAULT_SLEEP_TAGS) -> None:
        """Restores the training state released by ``sleep`` to the GPU.

        The call is collective: every rank must invoke it with identical tags. Requesting a tag
        whose subsystem is not offloaded is a no-op.

        Args:
            tags: The subsystems to restore. Defaults to ``SleepTag.TENSOR_STATES``.

        Raises:
            NotImplementedError: If ``SleepTag.COMMS`` is requested. It is not implemented yet.
        """
        self._sleeper.wake(tags)

    def is_sleeping(self, tag: SleepTag) -> bool:
        """Reports whether the subsystem identified by ``tag`` is offloaded.

        Args:
            tag: The subsystem to query.

        Returns:
            ``True`` if the subsystem is offloaded to host memory, otherwise ``False``.
        """
        return self._sleeper.is_sleeping(tag)

    def export(self, export_to: Path, load_checkpoint: bool):
        """Exports the current model state to the specified directory.

        The exported model can be loaded later, e.g. for inference.

        Args:
            export_to: The directory to save the model files to.
            load_checkpoint: If ``True``, loads the latest checkpoint into the model before exporting.

        Raises:
            NotImplementedError: If the model provider does not implement ``prepare_export_model_stage()``.
        """
        if load_checkpoint:
            self._state.checkpointer.load_last_checkpoint(self._state)

        with fork_rng(self._state.seed_scope.child("export")):
            self._state.exporter.export(export_to)
