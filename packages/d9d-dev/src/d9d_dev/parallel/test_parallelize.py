import copy

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.parallel import parallelize_fsdp, parallelize_hsdp, parallelize_replicate
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard

from d9d_dev.nn.helper.distributed import shard_batch_dim
from d9d_dev.parallel.runtime.helpers import assert_grads_match, run_one_region
from d9d_dev.pipelining.binding import bind_stages

_MESH = DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4))
# FSDP alone covers every data-parallel rank only if it shards over all of them.
_FSDP_MESH = DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=8))


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(16, 16, bias=False, device="cuda")
        self.second = nn.Linear(16, 16, bias=False, device="cuda")
        self.second.weight = self.first.weight
        self.first.alias = self.first.weight
        self.head = nn.Linear(16, 3, device="cuda")

    def forward(self, inputs):
        hidden = torch.tanh(self.second(self.first(inputs)) + inputs @ self.first.alias.T)
        return self.head(hidden)


def _dense_mesh(dist_ctx):
    return dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE]


def _fsdp(model, dist_ctx):
    parallelize_fsdp(model, _dense_mesh(dist_ctx)[DenseDim.DP_CP_SHARD])


def _hsdp(model, dist_ctx):
    parallelize_hsdp(model, _dense_mesh(dist_ctx), shard_dim=DenseDim.DP_CP_SHARD)


def _replicate(model, dist_ctx):
    parallelize_replicate(model, _dense_mesh(dist_ctx)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD])


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("mesh", "parallelize", "placements"),
    [
        (_FSDP_MESH, _fsdp, (Shard(0),)),
        # The mesh drops cp_replicate, which has one rank.
        (_MESH, _hsdp, (Replicate(), Shard(0))),
        (_MESH, _replicate, (Replicate(), Replicate())),
    ],
    ids=["fsdp", "hsdp", "replicate"],
)
def test_parallelize_places_parameters_for_the_runtime(dist_ctx_factory, mesh, parallelize, placements):
    dist_ctx = dist_ctx_factory(mesh)
    model = _Tied()
    reference = copy.deepcopy(model)
    parallelize(model, dist_ctx)

    for param in model.parameters():
        assert isinstance(param, DTensor)
        assert param.placements == placements
    assert model.first.weight is model.second.weight
    assert model.first.weight is model.first.alias

    # The same batch on every rank, so the reference computes it whole and each rank its own part.
    batch = torch.randn(8 * 2, 16, device="cuda")
    reference(batch).square().sum().backward()
    with bind_stages({0: model}) as (bound, _):
        run_one_region(bound, model, lambda: model(shard_batch_dim(batch, dist_ctx)).square().sum().backward())
        assert_grads_match(model, reference)


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("parallelize", "match"),
    [
        pytest.param(
            lambda model, mesh: parallelize_fsdp(model, mesh[DenseDim.DP_REPLICATE]),
            r"\(dp_replicate\) is not a data shard dimension",
            id="fsdp_along_replicate",
        ),
        pytest.param(
            lambda model, mesh: parallelize_hsdp(model, mesh[DenseDim.DP_REPLICATE], shard_dim=DenseDim.DP_CP_SHARD),
            r"has no dimension \(dp_cp_shard\)",
            id="hsdp_without_shard_dim",
        ),
        pytest.param(
            lambda model, mesh: (
                parallelize_replicate(model.first, mesh[DenseDim.DP_REPLICATE]),
                parallelize_replicate(model, mesh[DenseDim.DP_REPLICATE]),
            ),
            r"\(first.weight\) is already a DTensor",
            id="twice",
        ),
    ],
)
def test_parallelize_rejects_misuse(dist_ctx_factory, parallelize, match):
    with pytest.raises(ValueError, match=match):
        parallelize(_Tied(), _dense_mesh(dist_ctx_factory(_MESH)))
