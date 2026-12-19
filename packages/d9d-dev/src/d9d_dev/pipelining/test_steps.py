import copy

import pytest
import torch
from d9d.parallel.runtime import BackwardKind
from d9d.pipelining.api import ForwardSteps, mark_parameter_group, parameter_group_roots, run_steps
from d9d.pipelining.runtime import OfflinePipelineExecutor
from d9d.pipelining.stage.computations import RegionGraph
from torch import nn

from d9d_dev.parallel.runtime.helpers import assert_grads_match
from d9d_dev.pipelining.binding import bind_stages
from d9d_dev.pipelining.step_handler import FunctionStepHandler


class _Marked(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = mark_parameter_group(nn.Linear(4, 4, device="cuda"))
        self.plain = nn.Sequential(mark_parameter_group(nn.Linear(4, 4, device="cuda")))


@pytest.mark.local
def test_parameter_group_roots_lists_the_marked_descendants():
    model = mark_parameter_group(_Marked())
    # The module itself is the root of the remaining parameters, so its own mark does not count.
    assert parameter_group_roots(model) == [model.first, model.plain[0]]


@pytest.mark.local
def test_call_rejects_an_ordinary_module_with_marked_descendants():
    model = _Marked()
    coroutine = ForwardSteps().call(model.plain, torch.ones(1, 4, device="cuda"))
    with pytest.raises(ValueError, match=r"\(Sequential\) has marked descendants"):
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


@pytest.mark.local
@pytest.mark.parametrize(
    ("forward_steps", "error", "match"),
    [(_foreign_event, TypeError, r"must yield only ForwardBoundary events")],
    ids=["foreign_event"],
)
def test_stage_rejects_a_forward_outside_its_regions(forward_steps, error, match):
    model = _Resumable(forward_steps)
    schedule = OfflinePipelineExecutor(model=model, do_backward=True)
    with bind_stages({0: model}) as (_, bindings), pytest.raises(error, match=match):
        schedule.step(
            inputs_microbatches=(torch.ones(2, 4, device="cuda"),),
            shared_microbatches=(None,),
            handler=FunctionStepHandler(lambda outputs, microbatch_idx: outputs.sum()),
            bindings=bindings,
        )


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


@pytest.mark.local
@pytest.mark.parametrize("leaf_inputs", [True, False], ids=["leaf_inputs", "computed_inputs"])
def test_stage_runs_code_outside_regions(leaf_inputs):
    model = _Glue()
    reference = copy.deepcopy(model)
    raw = torch.randn(2, 4, device="cuda", requires_grad=True)
    reference_raw = raw.detach().clone().requires_grad_()
    # Inputs that another graph computed, which several segments of the stage read.
    reference(reference_raw if leaf_inputs else reference_raw * 3, None).sum().backward()

    schedule = OfflinePipelineExecutor(model=model, do_backward=True)
    with bind_stages({0: model}) as (bound, bindings):
        schedule.step(
            inputs_microbatches=(raw if leaf_inputs else raw * 3,),
            shared_microbatches=(None,),
            handler=FunctionStepHandler(lambda outputs, microbatch_idx: outputs.sum()),
            bindings=bindings,
        )
        bound.wait()
        assert_grads_match(model, reference)
    # Without pipeline parallelism, the inputs get their gradients as in an ordinary backward pass.
    torch.testing.assert_close(raw.grad, reference_raw.grad)


class _Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4, device="cuda")

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor], shared: None) -> torch.Tensor:
        return self.layer(inputs[0]) * inputs[1]


@pytest.mark.local
def test_input_held_twice_gets_its_gradient_once():
    model = _Pair()
    reference = copy.deepcopy(model)
    raw = torch.randn(2, 4, device="cuda", requires_grad=True)
    reference_raw = raw.detach().clone().requires_grad_()
    reference((reference_raw, reference_raw), None).sum().backward()

    schedule = OfflinePipelineExecutor(model=model, do_backward=True)
    with bind_stages({0: model}) as (bound, bindings):
        schedule.step(
            inputs_microbatches=((raw, raw),),
            shared_microbatches=(None,),
            handler=FunctionStepHandler(lambda outputs, microbatch_idx: outputs.sum()),
            bindings=bindings,
        )
        bound.wait()
    torch.testing.assert_close(raw.grad, reference_raw.grad)


class _FailingBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        return tensor.clone()

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("Injected backward failure.")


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
    with bind_stages({0: model}) as (_, bindings):
        graph = RegionGraph(inputs)
        forward = bindings[0].start_forward()
        outputs = graph.forward(forward, model, None)
        forward.finish()
        loss = (_FailingBackward.apply(outputs) if failure == "loss" else outputs).sum()

        backward = bindings[0].start_backward(BackwardKind.inputs if split else BackwardKind.final)
        run = graph.backward_input if split else graph.backward_full
        with pytest.raises(RuntimeError, match="Injected backward failure"):
            run(backward, [loss], None)
        # The code outside regions and the loss run inside the regions next to them, so a failure ends the pass.
        with pytest.raises(ValueError, match=r"A region of this backward pass .* raised"):
            backward.enter()
