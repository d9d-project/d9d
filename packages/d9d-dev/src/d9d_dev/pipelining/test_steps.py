import copy

import pytest
import torch
from d9d.pipelining.api import ForwardSteps, mark_parameter_group, parameter_group_roots, run_steps
from d9d.pipelining.runtime import OfflinePipelineExecutor
from d9d.pipelining.stage.computations import BackwardComputeHandler, BackwardSeedLoss, run_forward
from torch import nn

from d9d_dev.parallel.runtime.helpers import TRAINING, assert_grads_match
from d9d_dev.pipelining.binding import bind_stages
from d9d_dev.pipelining.step_handler import FunctionStepHandler


class _Marked(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = mark_parameter_group(nn.Linear(4, 4, device="cuda"))
        self.plain = nn.Sequential(mark_parameter_group(nn.Linear(4, 4, device="cuda")))


class _ResumableMarked(_Marked):
    async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        return await steps.call(self.first, inputs)


@pytest.mark.local
def test_parameter_group_roots_lists_the_marked_descendants():
    model = mark_parameter_group(_ResumableMarked())
    # The module itself is the root of the remaining parameters, so its own mark does not count.
    assert parameter_group_roots(model) == [model.first, model.plain[0]]
    # Without forward_steps(), the stage runs as one region, which cannot hold the marked groups.
    with pytest.raises(
        ValueError, match=r"\(_Marked\) has no forward_steps\(\), .* the marked modules \(\['first', 'plain.0'\]\)"
    ):
        parameter_group_roots(_Marked())


def _inside(model):
    return model.plain


def _outside(model):
    return nn.Sequential(mark_parameter_group(nn.Linear(4, 4, device="cuda")))


@pytest.mark.local
@pytest.mark.parametrize(
    ("pick", "match"),
    [(_inside, r"\(plain\) .* the marked modules \(\['plain.0'\]\)"), (_outside, r"\(Sequential\) .* \(\['0'\]\)")],
    ids=["inside_root", "outside_root"],
)
def test_call_rejects_an_ordinary_module_with_marked_descendants(pick, match):
    model = _Marked()
    coroutine = ForwardSteps(model, eager=False).call(pick(model), torch.ones(1, 4, device="cuda"))
    # The module runs in one region of one group, and errors name it by its path in the root.
    with pytest.raises(ValueError, match=match):
        coroutine.send(None)


class _Resumable(nn.Module):
    def __init__(self, forward_steps):
        super().__init__()
        self.layer = nn.Linear(4, 4, device="cuda")
        self._forward_steps = forward_steps

    async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        return await self._forward_steps(self, steps, inputs)


class _NotABoundary:
    def __await__(self):
        return (yield self)


async def _foreign_event(model, steps, inputs):
    await _NotABoundary()
    return inputs


def _offline_step(model, bound, inputs, shared=None):
    OfflinePipelineExecutor(model=model, do_backward=True).step(
        inputs_microbatches=(inputs,),
        shared_microbatches=(shared,),
        handler=FunctionStepHandler(lambda outputs, microbatch_idx: outputs.sum()),
        parameters=bound,
    )


@pytest.mark.local
def test_stage_rejects_events_other_than_boundaries():
    model = _Resumable(_foreign_event)
    with (
        bind_stages({0: model}, TRAINING) as bound,
        pytest.raises(TypeError, match=r"must yield only ForwardBoundary events"),
    ):
        _offline_step(model, bound, torch.ones(2, 4, device="cuda"))


class _Glue(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = mark_parameter_group(nn.Linear(4, 4, device="cuda"))
        self.second = mark_parameter_group(nn.Linear(4, 4, device="cuda"))

    async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        # Code that reads no parameters can run before the first region, between regions and after the last one.
        hidden = inputs * 2
        first = await steps.call(self.first, hidden)
        hidden = first * 2 + inputs
        second = await steps.call(self.second, hidden)
        return second + first

    def forward(self, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        return run_steps(self, inputs, shared)


class _Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4, device="cuda")

    def forward(self, inputs: tuple[torch.Tensor, object], shared: torch.Tensor | None) -> torch.Tensor:
        outputs = self.layer(inputs[0])
        if isinstance(inputs[1], torch.Tensor):
            outputs = outputs * inputs[1]
        return outputs if shared is None else outputs * shared


class _Unhashable:
    __hash__ = None


def _leaf(raw):
    return raw


def _computed(raw):
    # Inputs that another graph computed, which several segments of the stage read.
    return raw * 3


def _held_twice(raw):
    return raw, raw


def _with_unhashable(raw):
    return raw, _Unhashable()


@pytest.mark.local
@pytest.mark.parametrize(
    ("model_class", "build_inputs"),
    [(_Glue, _leaf), (_Glue, _computed), (_Pair, _held_twice), (_Pair, _with_unhashable)],
    ids=["leaf_inputs", "computed_inputs", "held_twice", "unhashable_leaf"],
)
def test_stage_gradients_match_one_graph(model_class, build_inputs):
    model = model_class()
    reference = copy.deepcopy(model)
    raw = torch.randn(2, 4, device="cuda", requires_grad=True)
    reference_raw = raw.detach().clone().requires_grad_()
    reference(build_inputs(reference_raw), None).sum().backward()

    with bind_stages({0: model}, TRAINING) as bound:
        _offline_step(model, bound, build_inputs(raw))
        bound.wait()
        assert_grads_match(model, reference)
    # Without pipeline parallelism, the inputs get their gradients as in an ordinary backward pass.
    torch.testing.assert_close(raw.grad, reference_raw.grad)


@pytest.mark.local
def test_stage_rejects_shared_inputs_that_require_gradients():
    model = _Pair()
    shared = torch.ones(2, 4, device="cuda", requires_grad=True)
    with (
        bind_stages({0: model}, TRAINING) as bound,
        pytest.raises(ValueError, match="shared inputs requires a gradient"),
    ):
        _offline_step(model, bound, _with_unhashable(torch.ones(2, 4, device="cuda")), shared)


class _FailingBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        return tensor.clone()

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("Injected backward failure.")


class _RecordedBinding:
    """A binding that keeps the last backward pass that it started."""

    def __init__(self, binding):
        self._binding = binding
        self.backward = None

    def start_forward(self):
        return self._binding.start_forward()

    def start_backward(self, final):
        self.backward = self._binding.start_backward(final=final)
        return self.backward

    def start_backward_input(self):
        self.backward = self._binding.start_backward_input()
        return self.backward


def _failing_forward_steps(failure):
    async def forward_steps(model, steps, inputs):
        if failure == "before_the_first_region":
            inputs = _FailingBackward.apply(inputs * 2)
        inputs = await steps.enter(model, inputs)
        hidden = await steps.finish(model.layer(inputs))
        return _FailingBackward.apply(hidden) if failure == "after_the_last_region" else hidden

    return forward_steps


@pytest.mark.local
@pytest.mark.parametrize("failure", ["before_the_first_region", "after_the_last_region", "loss"])
@pytest.mark.parametrize("split", [False, True], ids=["full", "split"])
def test_failure_outside_regions_fails_the_backward_pass(failure, split):
    model = _Resumable(_failing_forward_steps(failure))
    inputs = torch.ones(2, 4, device="cuda", requires_grad=True)
    with bind_stages({0: model}, TRAINING) as bound:
        binding = _RecordedBinding(bound.module(model))
        forward = run_forward(binding, model, inputs, None)
        outputs, graph = forward.outputs, forward.graph
        loss = (_FailingBackward.apply(outputs) if failure == "loss" else outputs).sum()

        with pytest.raises(RuntimeError, match="Injected backward failure"):
            if split:
                graph.backward_input(binding, BackwardSeedLoss(loss=loss))
            else:
                graph.backward_full(binding, BackwardSeedLoss(loss=loss), final=True)
        # The code outside regions and the loss run inside the regions next to them, so a failure ends the pass.
        with pytest.raises(ValueError, match=r"A region of this backward pass .* raised"):
            binding.backward.enter()


@pytest.mark.local
def test_reset_drops_the_backward_state_of_a_failed_step():
    model = _Pair()
    handler = BackwardComputeHandler(stage_index=1, has_input_peer=True)
    with bind_stages({0: model}, TRAINING) as bound:
        binding = bound.module(model)
        for _ in range(2):
            inputs = (torch.ones(2, 4, device="cuda", requires_grad=True), None)
            forward = run_forward(binding, model, inputs, None)
            handler.backward_input(0, forward.graph, BackwardSeedLoss(loss=forward.outputs.sum()), binding)
            # The step fails before the weight part, and the executor resets the stage.
            handler.reset()
            bound.zero_grad()
        # The reset dropped the weight part too.
        with pytest.raises(ValueError, match="No weight backward is pending"):
            handler.backward_weight(0, binding, final=True)
