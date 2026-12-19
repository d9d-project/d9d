from collections.abc import Callable

import pytest
import torch
from d9d.dist_context import (
    DATA_SHARD_DIMS,
    DENSE_DOMAIN,
    DenseDim,
    DenseDomainConfig,
    DeviceMeshParameters,
    DistributedContext,
)
from d9d.loop.component.model_stage_factory import ModelStageFactory
from d9d.loop.config import ModelStageFactoryConfig, PipeliningConfig
from d9d.loop.control import (
    InitializeModelStageContext,
    InitializeModelStageResult,
    ModelProvider,
    ParallelizeModelStageContext,
)
from d9d.model_state.mapper.adapters import identity_mapper_from_module
from d9d.parallel import parallelize_fsdp, parallelize_hsdp, parallelize_replicate
from d9d.parallel.runtime import GradientBuckets, ParameterRuntime
from d9d.pipelining.api import mark_parameter_group
from d9d.rng import SeedScope, fork_rng
from torch import nn


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4, bias=False)
        self.second = nn.Linear(4, 4, bias=False)
        self.second.weight = self.first.weight
        self.first.alias = self.first.weight
        self.first.register_buffer("scale", torch.empty(4))
        self.second.register_buffer("scale", self.first.scale, persistent=False)

    def reset_parameters(self):
        # The ties must already hold while the model initializes its tensors.
        assert self.first.weight is self.second.weight
        assert self.first.weight is self.first.alias
        assert self.first.scale is self.second.scale


class _TiedProvider(ModelProvider[_Tied]):
    def __init__(self, parallelize: Callable[[_Tied, DistributedContext], None] = lambda model, dist_context: None):
        self._parallelize = parallelize

    def initialize_model_stage(self, context: InitializeModelStageContext) -> InitializeModelStageResult[_Tied]:
        model = _Tied()
        return InitializeModelStageResult(model=model, state_mapper=identity_mapper_from_module(model))

    def parallelize_model_stage(self, context: ParallelizeModelStageContext[_Tied]):
        self._parallelize(context.model, context.dist_context)


def _build(provider, dist_context):
    factory = ModelStageFactory(
        model_provider=provider,
        dist_context=dist_context,
        config_model=ModelStageFactoryConfig(),
        config_pipelining=PipeliningConfig(),
        parameter_runtime=ParameterRuntime(gather_dims=DATA_SHARD_DIMS, gradients=GradientBuckets(local_size_mib=32)),
    )
    with fork_rng(SeedScope.root(0)):
        _, modules = factory.build_pipeline_and_modules()
    return modules.modules[0]


def _assert_tied(model):
    assert model.first.weight is model.second.weight
    assert model.first.weight is model.first.alias
    assert model.first.scale is model.second.scale
    state_dict = model.state_dict()
    assert "first.scale" in state_dict
    assert "second.scale" not in state_dict


@pytest.mark.local
def test_build_keeps_tied_parameters_and_buffers(dist_ctx_factory):
    _assert_tied(_build(_TiedProvider(), dist_ctx_factory(DeviceMeshParameters())))


_HSDP_MESH = DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4))


def _dense_mesh(dist_context):
    return dist_context.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE]


def _replicate(model, dist_context):
    parallelize_replicate(model, _dense_mesh(dist_context)[DenseDim.DP_REPLICATE])


def _hsdp(model, dist_context):
    parallelize_hsdp(model, _dense_mesh(dist_context), shard_dim=DenseDim.DP_CP_SHARD)


def _fsdp(model, dist_context):
    parallelize_fsdp(model, _dense_mesh(dist_context)[DenseDim.DP_CP_SHARD])


def _swap_module(model, dist_context):
    # A provider can replace a module by another one that holds the same tensors, e.g. a float8 linear layer.
    second = nn.Linear(4, 4, bias=False)
    second.weight = model.second.weight
    second.register_buffer("scale", model.second.scale, persistent=False)
    model.second = second
    _hsdp(model, dist_context)


def _fsdp_each_module(model, dist_context):
    for module in (model.first, model.second):
        parallelize_fsdp(module, _dense_mesh(dist_context)[DenseDim.DP_CP_SHARD])


@pytest.mark.distributed
@pytest.mark.parametrize(
    "parallelize", [_replicate, _hsdp, _fsdp, _swap_module], ids=["replicate", "hsdp", "fsdp", "swap_module"]
)
def test_parallelization_keeps_tied_parameters_and_buffers(dist_ctx_factory, parallelize):
    _assert_tied(_build(_TiedProvider(parallelize), dist_ctx_factory(_HSDP_MESH)))


@pytest.mark.distributed
def test_build_rejects_parallelization_that_splits_a_tie(dist_ctx_factory):
    # Each fully_shard() call makes its own parameter, so the tie of first.weight and second.weight breaks.
    with pytest.raises(ValueError, match=r"split the tied tensor \(first.weight\)"):
        _build(_TiedProvider(_fsdp_each_module), dist_ctx_factory(_HSDP_MESH))


class _MarkedWithoutSteps(_Tied):
    def __init__(self):
        super().__init__()
        mark_parameter_group(self.first)


class _MarkedProvider(_TiedProvider):
    def initialize_model_stage(self, context: InitializeModelStageContext) -> InitializeModelStageResult[_Tied]:
        model = _MarkedWithoutSteps()
        return InitializeModelStageResult(model=model, state_mapper=identity_mapper_from_module(model))


@pytest.mark.local
def test_build_rejects_marks_without_forward_steps(dist_ctx_factory):
    # Without forward_steps(), the stage runs as one region, which cannot hold the marked group.
    with pytest.raises(ValueError, match=r"marks parameter groups, but has no forward_steps\(\)"):
        _build(_MarkedProvider(), dist_ctx_factory(DeviceMeshParameters()))
