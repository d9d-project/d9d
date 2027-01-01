import copy

import pytest
import torch
from d9d.dist_context import BASE_DOMAIN, BaseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.pipelining.api import PipelineStageInfo
from d9d.pipelining.factory import (
    AnyPipelineScheduleConfig,
    PipelineSchedule1F1BConfig,
    PipelineScheduleDualPipeVConfig,
    PipelineScheduleGPipeConfig,
    PipelineScheduleLoopedBFSConfig,
    PipelineScheduleZeroBubbleVConfig,
    build_program_builder,
    build_schedule,
)
from d9d.pipelining.runtime import OfflinePipelineExecutor
from d9d.pipelining.stage import PipelineStage
from d9d_autograd_dev.split_backward.definitions import (
    Shared,
    Transfer,
    build_inputs,
    build_model,
    check_grad_hooks_ran,
    extract_grad,
    register_grad_hooks,
)

from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.distributed import shard_batch_dim
from d9d_dev.nn.helper.tolerances import forward_tolerance_for, grad_tolerance_for
from d9d_dev.parallel.runtime.helpers import TRAINING, assert_grads_match, place_hsdp
from d9d_dev.pipelining.binding import bind_stages
from d9d_dev.pipelining.definitions import PipelineModel, ResumablePipelineModel
from d9d_dev.pipelining.step_handler import FunctionStepHandler


def _assert_no_live_buffers(stage_object: PipelineStage):
    # P2P receive buffers are released once consumed, so none should linger after a step.
    if stage_object._forward_receiver is not None:
        assert len(stage_object._forward_receiver._live_buffers) == 0
    if stage_object._backward_receiver is not None:
        assert len(stage_object._backward_receiver._live_buffers) == 0


def _do_standard_backward(stages: list[PipelineModel], x: torch.Tensor, y: torch.Tensor):
    x_in = x
    for stage in stages:
        x_in = stage(Transfer(x=x_in), Shared(y=y)).x
    loss = x_in.sum()
    loss.backward()
    snapshot = [
        {
            "w1": extract_grad(stage.w1),
            "w2": extract_grad(stage.w2),
            "w3": extract_grad(stage.w3),
        }
        for stage in stages
    ]
    x_grad = None if x.grad is None else x.grad.clone()
    for stage in stages:
        stage.zero_grad()
    x.grad = None
    y.grad = None
    return snapshot, x_grad


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("schedule_config", "stages_per_rank"),
    [
        (PipelineScheduleGPipeConfig(), 1),
        (PipelineScheduleLoopedBFSConfig(num_stages_per_rank=1), 1),
        (PipelineScheduleLoopedBFSConfig(num_stages_per_rank=2), 2),
        (PipelineSchedule1F1BConfig(num_stages_per_rank=1, zero_bubble=False), 1),
        (PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=False), 2),
        (PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=True), 2),
        (PipelineScheduleZeroBubbleVConfig(), 2),
        (PipelineScheduleDualPipeVConfig(), 2),
    ],
)
@pytest.mark.parametrize("n_microbatches", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("freeze_w1", [True, False])
def test_e2e(
    dist_ctx_factory,
    schedule_config: AnyPipelineScheduleConfig,
    stages_per_rank: int,
    n_microbatches: int,
    freeze_w1: bool,
):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(pipeline_parallel=8))
    pp_mesh = dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP]
    n_stages = stages_per_rank * pp_mesh.size()
    if n_microbatches < n_stages and isinstance(schedule_config, PipelineScheduleDualPipeVConfig):
        pytest.skip("DualPipeV too small microbatch")
    # The inputs of the first stage get their gradients as in an ordinary backward pass.
    x, y = build_inputs(x_with_grad=True)
    full_stage_modules = [build_model(PipelineModel) for _ in range(n_stages)]
    if freeze_w1:
        for module in full_stage_modules:
            module.w1.requires_grad = False
    snapshot, x_grad = _do_standard_backward(full_stage_modules, x, y)

    hooks = [register_grad_hooks(x) for x in full_stage_modules]

    def _model_provider(stage_info: PipelineStageInfo):
        return full_stage_modules[stage_info.current_stage]

    loss_seen_microbatches = []

    def _loss_fn(microbatch: Transfer, microbatch_idx: int):
        loss_seen_microbatches.append(microbatch_idx)
        return microbatch.x.sum()

    schedule_info, modules = build_schedule(
        pp_mesh=dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP],
        program_builder=build_program_builder(schedule_config),
        model_provider=_model_provider,
    )
    this_rank_stages = list(modules)

    not_this_rank_stages = [i for i in range(len(full_stage_modules)) if i not in this_rank_stages]

    inputs_microbatches = tuple(Transfer(x=x_mb) for x_mb in torch.tensor_split(x, n_microbatches, dim=0))
    shared_microbatches = tuple(Shared(y=y_mb) for y_mb in torch.tensor_split(y, n_microbatches, dim=0))

    with bind_stages(modules, TRAINING) as bound:
        schedule_info.schedule.step(
            inputs_microbatches=inputs_microbatches,
            shared_microbatches=shared_microbatches,
            handler=FunctionStepHandler(_loss_fn),
            parameters=bound,
        )
        bound.wait()
        _check_stages(schedule_info, full_stage_modules, snapshot, hooks, this_rank_stages, freeze_w1)

    if 0 in this_rank_stages:
        assert_angle_and_norm_close(x.grad, x_grad, tol=grad_tolerance_for(torch.float32), name="x")
    else:
        assert x.grad is None
    assert y.grad is None

    for not_this_stage_i in not_this_rank_stages:
        not_this_stage = full_stage_modules[not_this_stage_i]
        not_this_hooks = hooks[not_this_stage_i]
        assert not_this_stage.w1.grad is None
        assert not_this_stage.w2.grad is None
        assert not_this_stage.w3.grad is None
        check_grad_hooks_ran(not_this_hooks, 0)


def _check_stages(schedule_info, full_stage_modules, snapshot, hooks, this_rank_stages, freeze_w1):
    for this_stage_i in this_rank_stages:
        this_stage = full_stage_modules[this_stage_i]
        this_snapshot = snapshot[this_stage_i]
        this_hooks = hooks[this_stage_i]
        if freeze_w1:
            assert this_stage.w1.grad is None
        else:
            assert_angle_and_norm_close(
                this_stage.w1.grad, this_snapshot["w1"], tol=grad_tolerance_for(torch.float32), name="w1"
            )
        assert_angle_and_norm_close(
            this_stage.w2.grad, this_snapshot["w2"], tol=grad_tolerance_for(torch.float32), name="w2"
        )
        assert_angle_and_norm_close(
            this_stage.w3.grad, this_snapshot["w3"], tol=grad_tolerance_for(torch.float32), name="w3"
        )

        # check that we have no dangling internal state
        stage_object: PipelineStage = schedule_info.schedule._stages[this_stage_i]
        assert len(stage_object._backward_comp._cache) == 0
        assert len(stage_object._forward_comp._cache) == 0
        _assert_no_live_buffers(stage_object)

        # The runtime runs the post-accumulate-grad hooks once per step, on the summed gradient.
        check_grad_hooks_ran(this_hooks, 1, override_w1=0 if freeze_w1 else None)


@pytest.mark.local
@pytest.mark.parametrize("freeze_w1", [True, False])
def test_e2e_local(freeze_w1: bool):
    x, y = build_inputs(x_with_grad=False)
    model = build_model(PipelineModel)

    if freeze_w1:
        model.w1.requires_grad = False

    snapshot, _ = _do_standard_backward([model], x, y)

    def _model_provider(stage_info: PipelineStageInfo):
        assert stage_info.num_stages == 1
        assert stage_info.current_stage == 0
        return model

    def _loss_fn(result: Transfer, microbatch_idx: int):
        assert microbatch_idx == 0
        return result.x.sum()

    schedule_config = PipelineScheduleGPipeConfig()

    schedule_info, modules = build_schedule(
        pp_mesh=None,
        program_builder=build_program_builder(schedule_config),
        model_provider=_model_provider,
    )

    assert isinstance(schedule_info.schedule, OfflinePipelineExecutor)
    assert modules == {0: model}
    assert schedule_info.has_first_stage
    assert schedule_info.has_last_stage

    with bind_stages(modules, TRAINING) as bound:
        schedule_info.schedule.step(
            inputs_microbatches=(Transfer(x=x),),
            shared_microbatches=(Shared(y=y),),
            handler=FunctionStepHandler(_loss_fn),
            parameters=bound,
        )
        bound.wait()

        if freeze_w1:
            assert model.w1.grad is None
        else:
            assert_angle_and_norm_close(
                model.w1.grad, snapshot[0]["w1"], tol=grad_tolerance_for(torch.float32), name="w1"
            )

        assert_angle_and_norm_close(model.w2.grad, snapshot[0]["w2"], tol=grad_tolerance_for(torch.float32), name="w2")
        assert_angle_and_norm_close(model.w3.grad, snapshot[0]["w3"], tol=grad_tolerance_for(torch.float32), name="w3")


@pytest.mark.distributed
def test_e2e_without_pipeline_parallelism(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8))
    x, y = build_inputs(x_with_grad=False)
    model = build_model(PipelineModel)
    snapshot, _ = _do_standard_backward([model], x, y)

    events = []

    def _loss_fn(result: Transfer, microbatch_idx: int):
        events.append(("forward", microbatch_idx))
        loss = result.x.sum()
        loss.register_hook(lambda grad: events.append(("backward", microbatch_idx)))
        return loss

    # The default schedule runs all forward passes first. Without pipeline parallelism, d9d does not use it.
    schedule_info, modules = build_schedule(
        pp_mesh=dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP],
        program_builder=build_program_builder(PipelineScheduleGPipeConfig()),
        model_provider=lambda stage_info: model,
    )

    assert modules == {0: model}
    assert schedule_info.has_first_stage
    assert schedule_info.has_last_stage

    n_microbatches = 4
    with bind_stages(modules, TRAINING) as bound:
        schedule_info.schedule.step(
            inputs_microbatches=tuple(Transfer(x=x_mb) for x_mb in torch.tensor_split(x, n_microbatches, dim=0)),
            shared_microbatches=tuple(Shared(y=y_mb) for y_mb in torch.tensor_split(y, n_microbatches, dim=0)),
            handler=FunctionStepHandler(_loss_fn),
            parameters=bound,
        )
        bound.wait()

        assert events == [event for i in range(n_microbatches) for event in [("forward", i), ("backward", i)]]
        tolerance = forward_tolerance_for(torch.float32)
        for param, name in [(model.w1, "w1"), (model.w2, "w2"), (model.w3, "w3")]:
            torch.testing.assert_close(param.grad, snapshot[0][name], atol=tolerance.atol, rtol=tolerance.rtol)


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("schedule_config", "stages_per_rank"),
    [
        (PipelineScheduleGPipeConfig(), 1),
        (PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=False), 2),
        (PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=True), 2),
        (PipelineScheduleZeroBubbleVConfig(), 2),
        (PipelineScheduleDualPipeVConfig(), 2),
    ],
)
def test_e2e_resumable_stages_with_sharded_weights(dist_ctx_factory, schedule_config, stages_per_rank):
    # Two pipeline ranks, each with four ranks of sharded data parallelism.
    mesh = DeviceMeshParameters(pipeline_parallel=2, data_parallel=4, dense=DenseDomainConfig(data_parallel_shard=4))
    dist_ctx = dist_ctx_factory(mesh)
    n_stages = 2 * stages_per_rank
    n_microbatches = 8
    reference = [ResumablePipelineModel().cuda() for _ in range(n_stages)]
    stages = [copy.deepcopy(module) for module in reference]

    # The same batch on every rank: the reference computes it whole, and each data-parallel rank its own part.
    x, y = torch.randn(4 * 2 * n_microbatches, 8, device="cuda"), torch.randn(4 * 2 * n_microbatches, 8, device="cuda")
    hidden = x
    for module in reference:
        hidden = module(Transfer(x=hidden), Shared(y=y)).x
    hidden.sum().backward()

    def _model_provider(stage_info: PipelineStageInfo):
        module = stages[stage_info.current_stage]
        place_hsdp(module, dist_ctx)
        return module

    schedule_info, modules = build_schedule(
        pp_mesh=dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP],
        program_builder=build_program_builder(schedule_config),
        model_provider=_model_provider,
    )
    x_local, y_local = shard_batch_dim(x, dist_ctx), shard_batch_dim(y, dist_ctx)
    with bind_stages(modules, TRAINING) as bound:
        # Two steps, so the second one prefetches along the recorded order.
        for _ in range(2):
            bound.zero_grad()
            schedule_info.schedule.step(
                inputs_microbatches=tuple(Transfer(x=x_mb) for x_mb in torch.tensor_split(x_local, n_microbatches)),
                shared_microbatches=tuple(Shared(y=y_mb) for y_mb in torch.tensor_split(y_local, n_microbatches)),
                handler=FunctionStepHandler(lambda outputs, microbatch_idx: outputs.x.sum()),
                parameters=bound,
            )
            bound.wait()
            for stage_index, module in modules.items():
                assert_grads_match(module, reference[stage_index])
