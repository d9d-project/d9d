import copy

import pytest
import torch
import torch.distributed as dist
from d9d.parallel.runtime import BackwardKind
from torch import nn
from torch.distributed.tensor import DTensor

from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.tolerances import grad_tolerance_for
from d9d_dev.parallel.runtime.helpers import MESHES, local_grad, make_runtime, place_hsdp

_HIDDEN = 17


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(_HIDDEN, _HIDDEN, device="cuda")
        self.unused = nn.Parameter(torch.ones(5, device="cuda"))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(_HIDDEN, _HIDDEN, device="cuda") * 0.3)
        self.scale = nn.Parameter(torch.randn(_HIDDEN, device="cuda"))
        self.frozen = nn.Parameter(torch.randn(_HIDDEN, device="cuda"), requires_grad=False)
        self.first = _Layer()
        self.second = _Layer()
        self.second.linear.weight = self.first.linear.weight

    def group_roots(self):
        return [self.first, self.second]

    def region_roots(self):
        # The region without a group uses no parameters.
        return self, None, self.first, self.second, self.first, self

    def region(self, index, hidden):
        match index:
            case 0:
                return torch.tanh(hidden @ self.embed.T + self.scale + self.frozen)
            case 1:
                return hidden * 0.5
            case 2 | 4:
                return torch.tanh(self.first.linear(hidden))
            case 3:
                return torch.tanh(self.second.linear(hidden))
            case 5:
                return (hidden @ self.embed).square().sum() * self.scale.sum() * 1e-2


def _inputs(rank, microbatch):
    return torch.sin(torch.arange(3 * _HIDDEN, device="cuda").view(3, _HIDDEN) * (rank + 1) + 7 * microbatch)


def _microbatch(parameters, model, inputs, kind):
    regions = []
    hidden = inputs
    with parameters.forward() as forward:
        for index, root in enumerate(model.region_roots()):
            # Each region gets its own graph, as a pipeline stage does, so the backward pass can run region by region.
            region_inputs = hidden.detach().requires_grad_(index > 0)
            with forward.region(root):
                hidden = model.region(index, region_inputs)
            regions.append((region_inputs, hidden))

    backward = parameters.backward(kind)
    grad = None
    for region_inputs, outputs in reversed(regions):
        with backward.region():
            torch.autograd.backward(outputs, grad)
        grad = region_inputs.grad


def _reference_step(reference, step, regions):
    reference.zero_grad()
    for rank in range(dist.get_world_size()):
        for microbatch in range(2):
            hidden = _inputs(rank, 10 * step + microbatch)
            for index in range(regions):
                hidden = reference.region(index, hidden)
            hidden.backward()


def _assert_grads_match(model, reference, tolerance):
    for (name, param), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        if not param.requires_grad:
            assert param.grad is None
        elif expected.grad is None:
            assert torch.equal(local_grad(param), torch.zeros_like(local_grad(param)))
        else:
            # The full gradient, because the shard of a rank can be empty.
            grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
            assert_angle_and_norm_close(grad, expected.grad, tol=tolerance, name=name)


@torch.no_grad()
def _sgd(model):
    for param in model.parameters():
        if param.grad is not None:
            param.sub_(1e-3 * param.grad)


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_regions_match_one_device(dist_ctx_factory, mesh):
    dist_ctx = dist_ctx_factory(mesh)
    model = _Model()
    reference = copy.deepcopy(model)
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, model.group_roots())
    with runtime.bind() as bound:
        parameters = bound.parameters(model)
        regions = len(model.region_roots())
        tolerance = grad_tolerance_for(torch.float32)
        # Several steps check that the gathers read the weights that the previous optimizer step wrote. The first
        # microbatch records the order, and the later ones prefetch along it.
        for step in range(3):
            bound.zero_grad()
            for microbatch in range(2):
                kind = BackwardKind.final if microbatch == 1 else BackwardKind.intermediate
                _microbatch(parameters, model, _inputs(dist.get_rank(), 10 * step + microbatch), kind)
            bound.wait()
            _reference_step(reference, step, regions)
            _assert_grads_match(model, reference, tolerance)
            _sgd(model)
            _sgd(reference)
