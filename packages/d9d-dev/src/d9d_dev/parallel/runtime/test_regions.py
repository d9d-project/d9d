import collections
import copy

import pytest
import torch
from d9d.parallel.runtime import BackwardKind
from torch import nn
from torch.profiler import ProfilerActivity, profile

from d9d_dev.models.meshes import DENSE_MODEL_MESHES
from d9d_dev.nn.helper.distributed import shard_batch_dim
from d9d_dev.parallel.runtime.helpers import MESHES, assert_grads_match, entered, forward_pass, make_runtime, place_hsdp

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


def _batches():
    # Two microbatches, the same on every rank, so the reference computes them whole and each rank its own part.
    return [torch.randn(8 * 3, _HIDDEN, device="cuda") for _ in range(2)]


def _microbatch(binding, model, inputs, kind):
    regions = []
    hidden = inputs
    with forward_pass(binding) as forward:
        for index, root in enumerate(model.region_roots()):
            # Each region gets its own graph, as a pipeline stage does, so the backward pass can run region by region.
            region_inputs = hidden.detach().requires_grad_(index > 0)
            with entered(forward.enter(root)):
                hidden = model.region(index, region_inputs)
            regions.append((region_inputs, hidden))

    backward = binding.start_backward(kind)
    grad = None
    for region_inputs, outputs in reversed(regions):
        with entered(backward.enter()):
            torch.autograd.backward(outputs, grad)
        grad = region_inputs.grad


def _reference_step(reference, batches):
    reference.zero_grad()
    for batch in batches:
        hidden = batch
        for index in range(len(reference.region_roots())):
            hidden = reference.region(index, hidden)
        hidden.backward()


@torch.no_grad()
def _sgd(model):
    for param in model.parameters():
        if param.grad is not None:
            param.sub_(1e-3 * param.grad)


def _forward_lane(binding, model, inputs, regions):
    # A generator that stops inside each region, so that the regions of several passes interleave without nesting.
    forward = binding.start_forward()
    hidden = inputs
    for index, root in enumerate(model.region_roots()):
        region_inputs = hidden.detach().requires_grad_(index > 0)
        region = forward.enter(root)
        hidden = model.region(index, region_inputs)
        regions.append((region_inputs, hidden))
        yield
        region.exit()
    forward.finish()


def _backward_lane(binding, regions, kind):
    backward = binding.start_backward(kind)
    grad = None
    for region_inputs, outputs in reversed(regions):
        region = backward.enter()
        torch.autograd.backward(outputs, grad)
        yield
        region.exit()
        grad = region_inputs.grad


def _interleave(*lanes):
    # One region of each pass in turn: a pass enters its next region while the other one is still in the same group.
    active = list(lanes)
    while active:
        for lane in list(active):
            if next(lane, StopIteration) is StopIteration:
                active.remove(lane)


def _sequential(binding, model, inputs):
    for microbatch, microbatch_inputs in enumerate(inputs):
        kind = BackwardKind.final if microbatch == len(inputs) - 1 else BackwardKind.intermediate
        _microbatch(binding, model, microbatch_inputs, kind)


def _two_batches(binding, model, inputs):
    regions = [[], []]
    _interleave(*(_forward_lane(binding, model, inputs[index], regions[index]) for index in range(2)))
    _interleave(
        _backward_lane(binding, regions[0], BackwardKind.intermediate),
        _backward_lane(binding, regions[1], BackwardKind.final),
    )


def _forward_with_backward(binding, model, inputs):
    # The forward pass of a microbatch runs with the backward pass of the previous one, as in the 1F1B schedule with
    # overlapped expert communication.
    regions = [[], []]
    _interleave(_forward_lane(binding, model, inputs[0], regions[0]))
    _interleave(
        _forward_lane(binding, model, inputs[1], regions[1]),
        _backward_lane(binding, regions[0], BackwardKind.intermediate),
    )
    _interleave(_backward_lane(binding, regions[1], BackwardKind.final))


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize(
    "schedule",
    [_sequential, _two_batches, _forward_with_backward],
    ids=["sequential", "two_batches", "forward_with_backward"],
)
def test_passes_match_one_device(dist_ctx_factory, mesh, schedule):
    dist_ctx = dist_ctx_factory(mesh)
    model = _Model()
    reference = copy.deepcopy(model)
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, model.group_roots())
    with runtime.bind() as bound:
        binding = bound.module(model)
        # Several steps check that the gathers read the weights that the previous optimizer step wrote. The first
        # microbatch records the order, and the later ones prefetch along it.
        for _ in range(3):
            batches = _batches()
            bound.zero_grad()
            schedule(binding, model, [shard_batch_dim(batch, dist_ctx) for batch in batches])
            bound.wait()
            _reference_step(reference, batches)
            assert_grads_match(model, reference)
            _sgd(model)
            _sgd(reference)


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_modules_share_one_step(dist_ctx_factory, mesh):
    dist_ctx = dist_ctx_factory(mesh)
    # Two registered modules in one step, as two pipeline stages of one rank.
    model = nn.Sequential(nn.Linear(_HIDDEN, _HIDDEN, device="cuda"), nn.Linear(_HIDDEN, _HIDDEN, device="cuda"))
    reference = copy.deepcopy(model)
    first, second = model
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(first, [])
    runtime.register(second, [])
    with runtime.bind() as bound:
        for _ in range(2):
            batch = torch.randn(8 * 3, _HIDDEN, device="cuda")
            bound.zero_grad()
            with forward_pass(bound.module(first)) as forward, entered(forward.enter(first)):
                hidden = torch.tanh(first(shard_batch_dim(batch, dist_ctx)))
            stage_inputs = hidden.detach().requires_grad_()
            with forward_pass(bound.module(second)) as forward, entered(forward.enter(second)):
                loss = second(stage_inputs).square().sum()
            with entered(bound.module(second).start_backward(BackwardKind.final).enter()):
                loss.backward()
            with entered(bound.module(first).start_backward(BackwardKind.final).enter()):
                hidden.backward(stage_inputs.grad)
            bound.wait()

            reference.zero_grad()
            reference[1](torch.tanh(reference[0](batch))).square().sum().backward()
            assert_grads_match(model, reference)
            _sgd(model)
            _sgd(reference)


# The names that the profiler gives to the collectives of ProcessGroupNCCL.
_ALL_GATHER = "nccl:_all_gather_base"
_REDUCE_SCATTER = "nccl:_reduce_scatter_base"


def _count_collectives(run):
    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        run()
    return collections.Counter(event.name for event in profiler.events())


@pytest.mark.distributed
def test_two_batches_share_gathers_and_reductions(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DENSE_MODEL_MESHES["fsdp"])
    model = _Model()
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, model.group_roots())
    with runtime.bind() as bound:
        binding = bound.module(model)
        inputs = [shard_batch_dim(batch, dist_ctx) for batch in _batches()]
        # The first step records the order, so the later ones prefetch along it.
        bound.zero_grad()
        _two_batches(binding, model, inputs)
        bound.wait()

        def _one_batch():
            regions = []
            _interleave(_forward_lane(binding, model, inputs[0], regions))
            _interleave(_backward_lane(binding, regions, BackwardKind.final))

        bound.zero_grad()
        one = _count_collectives(_one_batch)
        bound.wait()
        bound.zero_grad()
        two = _count_collectives(lambda: _two_batches(binding, model, inputs))
        bound.wait()
    # Without these events, e.g. after a rename in PyTorch, the comparisons below would check nothing.
    assert one[_ALL_GATHER] > 0
    assert one[_REDUCE_SCATTER] > 0
    # The passes of two microbatches whose regions alternate hold the weights for each other, so they gather at most
    # as often as one microbatch. Their backward passes reduce each bucket once, as one microbatch does.
    assert two[_ALL_GATHER] <= one[_ALL_GATHER]
    assert two[_REDUCE_SCATTER] == one[_REDUCE_SCATTER]
