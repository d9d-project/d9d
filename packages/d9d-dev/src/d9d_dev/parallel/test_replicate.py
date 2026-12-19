import copy

import pytest
import torch
import torch.distributed as dist
from d9d.dist_context import DENSE_DOMAIN, DeviceMeshParameters
from d9d.parallel import parallelize_replicate
from torch import nn
from torch.distributed.tensor import DTensor, Replicate


class NestedModule(nn.Module):
    def __init__(self, init_p: float):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(init_p))

    def forward(self):
        return self.param


class SimpleLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = NestedModule(2.0)
        self.b = NestedModule(1.0)

    def forward(self, x):
        return x * self.w() + self.b()


@pytest.mark.distributed
@pytest.mark.parametrize("mesh_dims", [("dp_replicate",), ("dp_replicate", "cp_replicate")])
def test_parallelize_replicate(dist_ctx_factory, mesh_dims):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=4, context_parallel=2))
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[tuple(mesh_dims)]

    model = SimpleLinear().cuda()
    parallelize_replicate(model, mesh)

    # Check Structure
    for param in model.parameters():
        assert isinstance(param, DTensor)
        assert len(param.placements) == len(mesh_dims)
        for p in param.placements:
            assert isinstance(p, Replicate)

    # Run
    rank = dist.get_rank()
    x = torch.tensor(float(rank)).cuda()
    y = model(x)

    # Calculate Expected Grads
    expected_grad_w_local = x.clone()
    expected_grad_b_local = torch.tensor(1.0, device="cuda")

    # Run
    y.backward()

    # Check grad structure
    assert model.w.param.grad is not None
    assert model.b.param.grad is not None
    assert isinstance(model.w.param.grad, DTensor)
    assert isinstance(model.b.param.grad, DTensor)
    for p in model.w.param.grad.placements:
        assert isinstance(p, Replicate)
    for p in model.b.param.grad.placements:
        assert isinstance(p, Replicate)

    assert torch.allclose(model.w.param.grad.to_local(), expected_grad_w_local)
    assert torch.allclose(model.b.param.grad.to_local(), expected_grad_b_local)


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4, bias=False)
        self.second = nn.Linear(4, 4, bias=False)
        self.second.weight = self.first.weight
        self.first.alias = self.first.weight

    def forward(self, x):
        return self.second(self.first(x)) + x @ self.first.alias.T


@pytest.mark.distributed
def test_parallelize_replicate_keeps_ties(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8))
    model = _Tied().cuda()
    reference = copy.deepcopy(model)
    parallelize_replicate(model, dist_ctx.mesh_for(DENSE_DOMAIN)["dp_replicate"])

    assert model.first.weight is model.second.weight
    assert model.first.weight is model.first.alias
    # The same inputs on every rank, so the local gradient of each rank is the gradient of the reference.
    inputs = torch.randn(2, 4, device="cuda")
    model(inputs).sum().backward()
    reference(inputs).sum().backward()
    torch.testing.assert_close(model.first.weight.grad.to_local(), reference.first.weight.grad)


@pytest.mark.distributed
def test_parallelize_replicate_rejects_a_second_call(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8))
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)["dp_replicate"]
    model = _Tied().cuda()
    parallelize_replicate(model.first, mesh)
    with pytest.raises(ValueError, match=r"\(first.weight\) is already a DTensor"):
        parallelize_replicate(model, mesh)
