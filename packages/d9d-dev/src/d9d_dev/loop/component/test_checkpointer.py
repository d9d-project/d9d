from pathlib import Path

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters, DistributedContext
from d9d.loop.component import TrackedModules
from d9d.loop.component.checkpointer import StateCheckpointer
from d9d.loop.component.garbage_collector import ManualGarbageCollector
from d9d.loop.component.job_schedule import JobSchedule
from d9d.loop.config import CheckpointingConfig, GarbageCollectionConfig, JobScheduleConfig, StepActionSpecial
from d9d.loop.event import EventBus
from d9d.loop.event.catalogue import (
    EVENT_TRAIN_CHECKPOINT_SAVE_POST,
    EVENT_TRAIN_CHECKPOINT_SAVE_PRE,
    EventCheckpointSaveContext,
)
from d9d.parallel import parallelize_fsdp
from d9d.rng import SeedScope, fork_rng
from torch import nn


class _FakeStream:
    @property
    def total_steps(self) -> int | None:
        return None


def _build_model(dist_ctx: DistributedContext) -> nn.Linear:
    model = nn.Linear(16, 16, device="cuda")
    parallelize_fsdp(model, dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD])
    return model


def _build_checkpointer(
    dist_ctx: DistributedContext,
    schedule: JobSchedule,
    config: CheckpointingConfig,
    event_bus: EventBus,
) -> StateCheckpointer:
    return StateCheckpointer(
        dist_context=dist_ctx,
        schedule=schedule,
        config=config,
        gc=ManualGarbageCollector(GarbageCollectionConfig(period_steps=StepActionSpecial.disable), schedule),
        run_name=None,
        event_bus=event_bus,
        event_save_pre=EVENT_TRAIN_CHECKPOINT_SAVE_PRE,
        event_save_post=EVENT_TRAIN_CHECKPOINT_SAVE_POST,
    )


def _saved_names(save_dir: Path) -> list[str]:
    return sorted(path.name for path in save_dir.iterdir())


@pytest.mark.distributed
def test_checkpoint_round_trip_inside_inference_mode(dist_ctx_factory, shared_tmp_dir):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=8)))
    model = _build_model(dist_ctx)
    expected = {name: param.full_tensor() for name, param in model.named_parameters()}

    schedule = JobSchedule(config=JobScheduleConfig(total_steps=1), stream=_FakeStream())
    checkpointer = _build_checkpointer(
        dist_ctx, schedule, CheckpointingConfig(save_dir=shared_tmp_dir, period_steps=1), EventBus()
    )
    state = TrackedModules(dist_ctx, {0: model}, lambda _name, _value: True)

    # The inference loop runs with its checkpoints inside inference mode.
    schedule.step()
    with torch.inference_mode(), fork_rng(SeedScope.root(0)):
        checkpointer.checkpoint_if_needed(state)

    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    with torch.inference_mode():
        checkpointer.load_last_checkpoint(state)

    for name, param in model.named_parameters():
        assert torch.equal(param.full_tensor(), expected[name])


@pytest.mark.distributed
def test_checkpoint_save_events(dist_ctx_factory, shared_tmp_dir):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=8)))
    state = TrackedModules(dist_ctx, {0: _build_model(dist_ctx)}, lambda _name, _value: True)

    log = []
    draws = []

    def _on_save(kind: str, ctx: EventCheckpointSaveContext) -> None:
        log.append((kind, ctx.step, ctx.path, _saved_names(shared_tmp_dir)))
        draws.append(torch.rand(1))

    event_bus = EventBus()
    event_bus.subscribe(EVENT_TRAIN_CHECKPOINT_SAVE_PRE, lambda ctx: _on_save("pre", ctx))
    event_bus.subscribe(EVENT_TRAIN_CHECKPOINT_SAVE_POST, lambda ctx: _on_save("post", ctx))

    schedule = JobSchedule(config=JobScheduleConfig(total_steps=3), stream=_FakeStream())
    checkpointer = _build_checkpointer(
        dist_ctx,
        schedule,
        CheckpointingConfig(save_dir=shared_tmp_dir, period_steps=2, num_to_keep=1),
        event_bus,
    )

    with fork_rng(SeedScope.root(0)):
        for _ in range(3):
            schedule.step()
            checkpointer.checkpoint_if_needed(state)

    # The pre event sees the old checkpoint, and the post event sees only the new one.
    assert log == [
        ("pre", 2, shared_tmp_dir / "save-2", []),
        ("post", 2, shared_tmp_dir / "save-2", ["save-2"]),
        ("pre", 3, shared_tmp_dir / "save-3", ["save-2"]),
        ("post", 3, shared_tmp_dir / "save-3", ["save-3"]),
    ]
    # The events of each save draw their own random numbers.
    assert not torch.equal(draws[1], draws[3])
