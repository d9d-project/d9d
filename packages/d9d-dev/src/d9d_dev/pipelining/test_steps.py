import copy

import pytest
import torch
from d9d.pipelining.api import ForwardSteps, mark_parameter_group, parameter_group_roots, run_steps
from d9d.pipelining.runtime import OfflinePipelineExecutor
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
