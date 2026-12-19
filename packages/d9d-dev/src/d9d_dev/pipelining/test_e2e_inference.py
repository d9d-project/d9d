import weakref

import pytest
import torch
from d9d.dist_context import BASE_DOMAIN, BaseDim, DeviceMeshParameters
from d9d.pipelining.api import PipelineStageInfo
from d9d.pipelining.factory import (
    PipelineScheduleInferenceConfig,
    build_program_builder,
    build_schedule,
)
from d9d.pipelining.runtime import OfflinePipelineExecutor
from d9d_autograd_dev.split_backward.definitions import Shared, Transfer, build_inputs, build_model

from d9d_dev.pipelining.binding import bind_stages
from d9d_dev.pipelining.definitions import PipelineModel
from d9d_dev.pipelining.step_handler import FunctionStepHandler


def _do_standard_forward(stages: list[PipelineModel], x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x_in = x
        for stage in stages:
            x_in = stage(Transfer(x=x_in), Shared(y=y)).x
    return x_in


@pytest.mark.parametrize(
    "microbatch_sizes",
    [
        [16],  # single microbatch
        [16, 16],
        [16] * 4,
        [16] * 8,
        [16] * 16,
        [16] * 32,
        [3, 7, 1, 5],  # microbatches within the pack differ in batch size
    ],
)
@pytest.mark.distributed
def test_inference_e2e(dist_ctx_factory, microbatch_sizes: list[int]):
    # Each microbatch's P2P buffers are sized independently, so a pack whose microbatches differ in
    # shape exercises the per-microbatch buffer allocation.
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(pipeline_parallel=8))
    pp_mesh = dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP]
    n_stages = pp_mesh.size()

    torch.manual_seed(4242)
    microbatch_xs = [torch.randn(size, 8, device="cuda") for size in microbatch_sizes]
    microbatch_ys = [torch.randn(size, 8, device="cuda") for size in microbatch_sizes]

    full_stage_modules = [build_model(PipelineModel).eval() for _ in range(n_stages)]
    for m in full_stage_modules:
        m.requires_grad_(False)

    expected_outputs = [
        _do_standard_forward(full_stage_modules, x, y) for x, y in zip(microbatch_xs, microbatch_ys, strict=True)
    ]

    this_rank_stages = []

    def _model_provider(stage_info: PipelineStageInfo):
        this_rank_stages.append(stage_info.current_stage)
        return full_stage_modules[stage_info.current_stage]

    collected_results: dict[int, torch.Tensor] = {}
    output_refs: list[weakref.ref[torch.Tensor]] = []

    def _result_fn(microbatch_outputs: Transfer, microbatch_idx: int):
        collected_results[microbatch_idx] = microbatch_outputs.x.detach().clone()
        output_refs.append(weakref.ref(microbatch_outputs.x))

    schedule_info, modules = build_schedule(
        pp_mesh=dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP],
        program_builder=build_program_builder(PipelineScheduleInferenceConfig()),
        model_provider=_model_provider,
    )

    # The second pack can be smaller, so it does not overwrite every cached microbatch of the first one.
    for pack_size in (len(microbatch_sizes), 1):
        collected_results.clear()
        with bind_stages(modules, training=False) as (_, bindings):
            schedule_info.schedule.step(
                inputs_microbatches=tuple(Transfer(x=x) for x in microbatch_xs[:pack_size]),
                shared_microbatches=tuple(Shared(y=y) for y in microbatch_ys[:pack_size]),
                handler=FunctionStepHandler(_result_fn),
                bindings=bindings,
            )

        if pp_mesh.get_local_rank() == pp_mesh.size() - 1:
            assert len(collected_results) == pack_size
            for idx in range(pack_size):
                assert collected_results[idx].shape[0] == microbatch_sizes[idx]
                torch.testing.assert_close(collected_results[idx], expected_outputs[idx])

        # A step must not keep its outputs alive after it ends.
        assert all(output_ref() is None for output_ref in output_refs)

    for this_stage_i in this_rank_stages:
        assert full_stage_modules[this_stage_i].w1.grad is None


@pytest.mark.local
def test_inference_e2e_local():
    x, y = build_inputs(x_with_grad=False)
    model = build_model(PipelineModel).eval()
    model.requires_grad_(False)

    ref_output = _do_standard_forward([model], x, y)

    # 4. Setup Wrapper for Build Schedule
    def _model_provider(stage_info: PipelineStageInfo):
        assert stage_info.current_stage == 0
        assert stage_info.num_stages == 1
        return model

    collected_results: dict[int, torch.Tensor] = {}

    def _result_fn(microbatch_outputs: Transfer, microbatch_idx: int):
        # Offline executor processes everything in one go, always index 0
        collected_results[microbatch_idx] = microbatch_outputs.x.detach().clone()

    schedule_info, modules = build_schedule(
        pp_mesh=None,
        program_builder=build_program_builder(PipelineScheduleInferenceConfig()),
        model_provider=_model_provider,
    )

    assert isinstance(schedule_info.schedule, OfflinePipelineExecutor)

    with bind_stages(modules, training=False) as (_, bindings):
        schedule_info.schedule.step(
            inputs_microbatches=(Transfer(x=x),),
            shared_microbatches=(Shared(y=y),),
            handler=FunctionStepHandler(_result_fn),
            bindings=bindings,
        )

    # trace should have exactly one result at index 0 because OfflineExecutor does not shard
    assert len(collected_results) == 1
    assert 0 in collected_results

    output = collected_results[0]

    assert torch.allclose(output, ref_output)

    assert model.w1.grad is None
    assert model.w2.grad is None
    assert model.w3.grad is None
