import pytest
import torch
from d9d.dist_context import BASE_DOMAIN, BaseDim, DeviceMeshParameters
from d9d.models.io import SequenceHeadShared, SequenceInput, SequenceShared
from d9d.nn.head import SequenceCausalLMHeadShared, SequenceCausalLMOutput
from d9d.pipelining.api import PipelineStageInfo
from d9d.pipelining.factory import PipelineScheduleGPipeConfig, build_program_builder, build_schedule
from torch import nn

from d9d_dev.models.sequence.catalogue import D9D_MODEL_MESHES, ModelCatalogue, parallelize_decoder
from d9d_dev.models.sequence.causal_lm.batch import CausalLMBatch, build_causal_lm_batch, shard_causal_lm_batch
from d9d_dev.models.sequence.causal_lm.catalogue import D9D_MODEL_FACTORIES_CAUSAL_LM
from d9d_dev.nn.helper import (
    all_reduce_over_mesh_groups,
    check_grad_distance_all_local_dist,
    copy_params_local_to_dist,
    microbatch_slice,
)
from d9d_dev.parallel.runtime.helpers import TRAINING
from d9d_dev.pipelining.binding import bind_stages
from d9d_dev.pipelining.step_handler import FunctionStepHandler

_N_MICROBATCHES = 2


def _global_loss(model: nn.Module, batch: CausalLMBatch, rows: slice, loss_delimiter: torch.Tensor) -> torch.Tensor:
    labels = batch.labels[rows]
    outputs = model(
        SequenceInput(input_ids=batch.sequence.input_ids[rows]),
        SequenceHeadShared(
            sequence=SequenceShared(position_ids=batch.sequence.position_ids[rows], varlen=batch.sequence.varlen),
            head=SequenceCausalLMHeadShared(labels=labels),
        ),
    )
    return outputs.cross_entropy[labels != -100].sum() / loss_delimiter


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("mesh", "model_type", "model_factory_d9d"),
    [
        pytest.param(
            mesh,
            model_type,
            model_factory,
            id=f"{model_type}-{mesh_name}-factory{factory_index}",
        )
        for model_type, factories in D9D_MODEL_FACTORIES_CAUSAL_LM.items()
        for mesh_name, mesh in D9D_MODEL_MESHES[model_type].items()
        for factory_index, model_factory in enumerate(factories)
    ],
)
@pytest.mark.parametrize("varlen", [False, True])
def test_consistent_to_itself_dist(
    mesh: DeviceMeshParameters, model_type: ModelCatalogue, model_factory_d9d, varlen: bool, dist_ctx_factory
):
    dist_ctx = dist_ctx_factory(mesh)
    stage_global = PipelineStageInfo(current_stage=0, num_stages=1)
    batch_global = build_causal_lm_batch(varlen=varlen)
    batch_dist = shard_causal_lm_batch(batch_global, dist_ctx)
    loss_delimiter = (batch_global.labels != -100).sum().clamp(min=1)
    # A varlen microbatch must be one row.
    n_microbatches = batch_dist.labels.shape[0] if varlen else _N_MICROBATCHES

    dist_loss_accum: list[torch.Tensor] = []

    # Create Global Model and its Outputs
    model_global = model_factory_d9d(stage_global)
    global_rows = [slice(i, i + 1) for i in range(batch_global.labels.shape[0])] if varlen else [slice(None)]
    loss_global = torch.stack(
        [_global_loss(model_global, batch_global, rows, loss_delimiter) for rows in global_rows]
    ).sum()
    loss_global.backward()

    # Create Local Model and PP Schedule
    def _callback(outputs: SequenceCausalLMOutput, microbatch_idx: int) -> torch.Tensor:
        labels_mb = microbatch_slice(batch_dist.labels, microbatch_idx=microbatch_idx, n_microbatches=n_microbatches)
        loss_value = outputs.cross_entropy[labels_mb != -100].sum() / loss_delimiter
        dist_loss_accum.append(loss_value.detach())
        return loss_value

    def _model_provider(dist_stage: PipelineStageInfo) -> nn.Module:
        model_dist = model_factory_d9d(dist_stage)
        parallelize_decoder(model_dist, model_type, dist_ctx, dist_stage)
        copy_params_local_to_dist(model_global, model_dist)
        return model_dist

    schedule_info, models_dist = build_schedule(
        pp_mesh=dist_ctx.mesh_for(BASE_DOMAIN)[BaseDim.PP],
        program_builder=build_program_builder(PipelineScheduleGPipeConfig()),
        model_provider=_model_provider,
    )

    # Run Local Model
    inputs_microbatches = tuple(
        SequenceInput(
            input_ids=microbatch_slice(batch_dist.sequence.input_ids, microbatch_idx=i, n_microbatches=n_microbatches)
        )
        for i in range(n_microbatches)
    )
    shared_microbatches = tuple(
        SequenceHeadShared(
            sequence=SequenceShared(
                position_ids=microbatch_slice(
                    batch_dist.sequence.position_ids, microbatch_idx=i, n_microbatches=n_microbatches
                ),
                varlen=batch_dist.sequence.varlen,
            ),
            head=SequenceCausalLMHeadShared(
                labels=microbatch_slice(batch_dist.labels, microbatch_idx=i, n_microbatches=n_microbatches)
            ),
        )
        for i in range(n_microbatches)
    )
    with bind_stages(models_dist, TRAINING) as bound:
        schedule_info.schedule.step(
            inputs_microbatches=inputs_microbatches,
            shared_microbatches=shared_microbatches,
            handler=FunctionStepHandler(_callback),
            parameters=bound,
        )
        bound.wait()

        # Compare Loss & Grads
        if schedule_info.has_last_stage:
            loss_dist = torch.stack(dist_loss_accum).sum()
            all_reduce_over_mesh_groups(loss_dist, dist_ctx=dist_ctx)
            torch.testing.assert_close(loss_dist, loss_global, atol=1e-3, rtol=0.005)

        for dist_model in models_dist.values():
            check_grad_distance_all_local_dist(model_global, dist_model)
