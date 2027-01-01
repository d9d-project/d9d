import copy

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.parallel import distribute_parameters, parallelize_fsdp, parallelize_hsdp, parallelize_replicate
from torch import nn
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

# ruff: ignore[import-private-name] - torch keeps its subclasses of Partial private
from torch.distributed.tensor._ops._math_ops import _NormPartial

from d9d_dev.nn.helper.distributed import shard_batch_dim
from d9d_dev.parallel.runtime.helpers import TRAINING, assert_grads_match, place_hsdp, run_one_region
from d9d_dev.pipelining.binding import bind_stages

_MESH = DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4))
# Three mesh dimensions of two ranks each, so that a parameter can keep shards next to a gathered one.
_TP_MESH = DeviceMeshParameters(data_parallel=4, tensor_parallel=2, dense=DenseDomainConfig(data_parallel_shard=2))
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
        # The same module through a second path.
        self.head_alias = self.head

    def forward(self, inputs):
        hidden = torch.tanh(self.second(self.first(inputs)) + inputs @ self.first.alias.T)
        return self.head(hidden)


def _dense_mesh(dist_ctx):
    return dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE]


def _fsdp(model, dist_ctx):
    parallelize_fsdp(model, _dense_mesh(dist_ctx)[DenseDim.DP_CP_SHARD])


def _replicate(model, dist_ctx):
    parallelize_replicate(model, _dense_mesh(dist_ctx)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD])


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("mesh", "parallelize", "placements"),
    [
        (_FSDP_MESH, _fsdp, (Shard(0),)),
        # The mesh drops cp_replicate, which has one rank.
        (_MESH, place_hsdp, (Replicate(), Shard(0))),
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
    with bind_stages({0: model}, TRAINING) as bound:
        run_one_region(bound, model, lambda: model(shard_batch_dim(batch, dist_ctx)).square().sum().backward())
        assert_grads_match(model, reference)

    # The gradient dtype belongs to the parameter, so the placement keeps it.
    other = nn.Linear(16, 16, bias=False, device="cuda")
    other.weight.grad_dtype = torch.float64
    parallelize(other, dist_ctx)
    assert other.weight.grad_dtype == torch.float64


def _distribute(dims, placements, compute_placements, compute_grad_placements):
    return lambda model, mesh: distribute_parameters(
        model,
        mesh[dims],
        placements,
        compute_placements=compute_placements,
        compute_grad_placements=compute_grad_placements,
    )


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("parallelize", "match"),
    [
        pytest.param(
            lambda model, mesh: parallelize_hsdp(model, mesh[DenseDim.DP_REPLICATE], shard_dim=DenseDim.DP_CP_SHARD),
            r"mesh \(\['dp_replicate'\]\) has no dimension \(dp_cp_shard\)",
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
        pytest.param(
            lambda model, mesh: parallelize_fsdp(model, mesh[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]),
            r"must have exactly one named dimension for FSDP",
            id="fsdp_two_dimensions",
        ),
        pytest.param(
            _distribute((DenseDim.DP_REPLICATE,), [Replicate()], [], [Partial()]),
            r"compute placements \(\[\]\) of the module \(_Tied\) have 0 entries, but the placements",
            id="placements_per_dimension",
        ),
        pytest.param(
            _distribute((DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], []),
            r"compute gradient placements \(\[\]\) of the module \(_Tied\) have 0 entries",
            id="gradient_placements_per_dimension",
        ),
        pytest.param(
            _distribute((DenseDim.DP_CP_SHARD,), [Shard(0)], [Shard(0)], [Partial()]),
            r"compute gradient placement \(Partial\(sum\)\) of the parameter \(first.weight\) are not supported",
            id="kept_shard_with_partial_gradient",
        ),
        pytest.param(
            # A subclass of Partial() with reduce_op "sum", whose gradients a plain sum does not reduce.
            _distribute((DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], [_NormPartial(2)]),
            r"compute gradient placement \(_NormPartial\(2\)\) of the parameter \(first.weight\) are not supported",
            id="partial_subclass",
        ),
        pytest.param(
            _distribute((DenseDim.DP_CP_SHARD,), [Replicate()], [Shard(0)], [Shard(0)]),
            r"compute placement \(Shard\(dim=0\)\) and the compute gradient placement \(Shard\(dim=0\)\)",
            id="replica_computed_as_shard",
        ),
        pytest.param(
            # The weights pass the check, and the bias of the head, with one dimension, does not.
            _distribute((DenseDim.DP_CP_SHARD,), [Shard(1)], [Shard(1)], [Shard(1)]),
            r"placement \(Shard\(dim=1\)\) of the parameter \(head.bias\) shards dimension 1, but the parameter has 1",
            id="shard_dimension_out_of_range",
        ),
        pytest.param(
            _distribute((DenseDim.DP_REPLICATE,), [Partial()], [Replicate()], [Replicate()]),
            r"placement \(Partial\(sum\)\), the compute placement \(Replicate\(\)\) and the compute gradient placement",
            id="partial_parameter",
        ),
        pytest.param(
            _distribute((DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], [Shard(0)]),
            r"compute gradient placement \(Shard\(dim=0\)\) of the parameter \(first.weight\) are not supported",
            id="sharded_gradient_of_replica",
        ),
        pytest.param(
            _distribute((DenseDim.DP_CP_SHARD,), [Shard(0)], [Shard(1)], [Shard(1)]),
            r"compute placement \(Shard\(dim=1\)\) and the compute gradient placement \(Shard\(dim=1\)\) of the",
            id="other_shard",
        ),
        pytest.param(
            _distribute((DenseDim.DP_CP_SHARD,), [Shard(0)], [Replicate()], [Replicate()]),
            r"\(Shard\(dim=0\)\), the compute placement \(Replicate\(\)\) and the compute gradient "
            r"placement \(Replicate\(\)\)",
            id="gather_without_sum",
        ),
        pytest.param(
            _distribute((DenseDim.DP_CP_SHARD,), [Shard(1)], [Replicate()], [Partial()]),
            r"placement \(Shard\(dim=1\)\), the compute placement \(Replicate\(\)\) and the compute gradient",
            id="not_shard_0",
        ),
        pytest.param(
            _distribute(
                (DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD),
                [Shard(0), Shard(0)],
                [Replicate(), Replicate()],
                [Partial(), Partial()],
            ),
            r"placements \(\[Shard\(dim=0\), Shard\(dim=0\)\]\) of the parameter \(first.weight\) are gathered along",
            id="two_gathered_dimensions",
        ),
        pytest.param(
            # The weights have 16 rows, and the head has 3, which do not divide by the 2 ranks of the kept shard.
            _distribute(
                (DenseDim.DP_CP_SHARD, DenseDim.TP),
                [Shard(0), Shard(0)],
                [Replicate(), Shard(0)],
                [Partial(), Shard(0)],
            ),
            r"of the parameter \(head.weight\) keep a Shard\(0\) after the gathered dimension. So its rows \(3\) "
            r"must divide by the product of the sizes of the kept Shard\(0\) dimensions \(2\)",
            id="uneven_rows_of_kept_shards",
        ),
    ],
)
def test_parallelize_rejects_misuse(dist_ctx_factory, parallelize, match):
    model = _Tied()
    with pytest.raises(ValueError, match=match):
        parallelize(model, dist_ctx_factory(_TP_MESH).mesh_for(DENSE_DOMAIN))
    # A failed call places nothing. In shard_dimension_out_of_range, head.weight comes before the failing head.bias.
    assert not isinstance(model.head.weight, DTensor)
