import torch
from d9d.pipelining.api import (
    ForwardSteps,
    ModuleSupportsPipelining,
    StageBoundary,
    TensorSpec,
    mark_parameter_group,
    run_steps,
)
from d9d_autograd_dev.split_backward.definitions import CustomMatmul, Shared, SplitBackwardModel, Transfer
from torch import nn


class PipelineModel(SplitBackwardModel, ModuleSupportsPipelining):
    def stage_transfer_spec(self, pipeline_input: Transfer, boundary: StageBoundary) -> Transfer:
        return Transfer(x=TensorSpec(shape=(pipeline_input.x.shape[0], 8), dtype=torch.float32))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8) / 4)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(CustomMatmul.apply(hidden, self.weight))


class ResumablePipelineModel(nn.Module, ModuleSupportsPipelining):
    """A stage with three parameter groups: two marked layers and the stage root."""

    def __init__(self):
        super().__init__()
        self.first = mark_parameter_group(_Layer())
        self.second = mark_parameter_group(_Layer())
        self.scale = nn.Parameter(torch.randn(8))

    async def forward_steps(self, steps: ForwardSteps, inputs: Transfer, shared: Shared) -> Transfer:
        # Code that reads no parameters runs before, between and after the regions.
        first = await steps.call(self.first, inputs.x * 0.5)
        second = await steps.call(self.second, torch.cos(first) + inputs.x)
        hidden = await steps.enter(self, second)
        # The output of the first region crossed an earlier boundary and comes from a local variable.
        hidden = await steps.finish(hidden * self.scale + first)
        return Transfer(x=hidden + shared.y)

    def forward(self, inputs: Transfer, shared: Shared) -> Transfer:
        return run_steps(self, inputs, shared)

    def stage_transfer_spec(self, pipeline_input: Transfer, boundary: StageBoundary) -> Transfer:
        return Transfer(x=TensorSpec(shape=(pipeline_input.x.shape[0], 8), dtype=torch.float32))
