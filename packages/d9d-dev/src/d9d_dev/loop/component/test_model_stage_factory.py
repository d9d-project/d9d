from collections.abc import Callable

import pytest
import torch
from d9d.dist_context import (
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
from d9d.parallel import parallelize_fsdp, parallelize_replicate
from d9d.rng import SeedScope, fork_rng
from torch import nn

from d9d_dev.parallel.runtime.helpers import place_hsdp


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


def _build(provider, dist_context, grad_dtype=None):
    factory = ModelStageFactory(
        model_provider=provider,
        dist_context=dist_context,
        config_model=ModelStageFactoryConfig(),
        config_pipelining=PipeliningConfig(),
        grad_dtype=grad_dtype,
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


def _fsdp(model, dist_context):
    parallelize_fsdp(model, _dense_mesh(dist_context)[DenseDim.DP_CP_SHARD])


def _swap_module(model, dist_context):
    # A provider can replace a module by another one that holds the same tensors, e.g. a float8 linear layer.
    second = nn.Linear(4, 4, bias=False)
    second.weight = model.second.weight
    second.register_buffer("scale", model.second.scale, persistent=False)
    model.second = second
    place_hsdp(model, dist_context)


def _fsdp_each_module(model, dist_context):
    for module in (model.first, model.second):
        parallelize_fsdp(module, _dense_mesh(dist_context)[DenseDim.DP_CP_SHARD])


@pytest.mark.distributed
@pytest.mark.parametrize(
    "parallelize", [_replicate, place_hsdp, _fsdp, _swap_module], ids=["replicate", "hsdp", "fsdp", "swap_module"]
)
def test_parallelization_keeps_tied_parameters_and_buffers(dist_ctx_factory, parallelize):
    _assert_tied(_build(_TiedProvider(parallelize), dist_ctx_factory(_HSDP_MESH)))


def _copy_buffer(model, dist_context):
    model.second.scale = model.second.scale.clone()
    place_hsdp(model, dist_context)


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("parallelize", "tensor"),
    [
        # Each parallelize_fsdp() call makes its own parameters, so the tie of first.weight and second.weight breaks.
        (_fsdp_each_module, "first.weight"),
        (_copy_buffer, "first.scale"),
    ],
    ids=["parameter", "buffer"],
)
def test_build_rejects_parallelization_that_splits_a_tie(dist_ctx_factory, parallelize, tensor):
    with pytest.raises(ValueError, match=rf"split the tied tensor \({tensor}\)"):
        _build(_TiedProvider(parallelize), dist_ctx_factory(_HSDP_MESH))


class _PartlyFrozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.trainable = nn.Linear(4, 4, bias=False)
        self.frozen = nn.Linear(4, 4, bias=False).requires_grad_(False)

    def reset_parameters(self):
        self.trainable.reset_parameters()
        self.frozen.reset_parameters()


class _PartlyFrozenProvider(_TiedProvider):
    def initialize_model_stage(self, context: InitializeModelStageContext) -> InitializeModelStageResult[_PartlyFrozen]:
        model = _PartlyFrozen()
        return InitializeModelStageResult(model=model, state_mapper=identity_mapper_from_module(model))


class _OwnGradDtypeProvider(_PartlyFrozenProvider):
    def initialize_model_stage(self, context: InitializeModelStageContext) -> InitializeModelStageResult[_PartlyFrozen]:
        result = super().initialize_model_stage(context)
        result.model.trainable.weight.grad_dtype = torch.float64
        return result


@pytest.mark.local
@pytest.mark.parametrize(
    ("provider", "grad_dtype", "frozen_grad_dtype"),
    [
        # A handler of the stages-ready event can unfreeze a parameter before the runtime binds and reads its dtype.
        pytest.param(_PartlyFrozenProvider(), torch.float64, torch.float64, id="from_config"),
        # The provider sets it on the meta device, and materialization keeps it.
        pytest.param(_OwnGradDtypeProvider(), None, torch.float32, id="from_provider"),
    ],
)
def test_build_sets_the_gradient_dtype(dist_ctx_factory, provider, grad_dtype, frozen_grad_dtype):
    model = _build(provider, dist_ctx_factory(DeviceMeshParameters()), grad_dtype=grad_dtype)
    assert model.trainable.weight.grad_dtype == torch.float64
    assert model.frozen.weight.requires_grad_(True).grad_dtype == frozen_grad_dtype
