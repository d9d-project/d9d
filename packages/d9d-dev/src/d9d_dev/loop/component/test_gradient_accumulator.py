import pytest
import torch
from d9d.dist_context import BASE_DOMAIN, BaseDim, DeviceMeshParameters
from d9d.loop.component.gradient_accumulator import GradientAccumulator
from d9d.loop.component.parameter_binding import ParameterBinding
from d9d.parallel.runtime import ParameterRuntime
from torch import nn

from d9d_dev.parallel.runtime.helpers import TRAINING, run_passes


@pytest.mark.distributed
def test_tensor_parallel_ranks_count_once(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=4, tensor_parallel=2))
    dp_rank = dist_ctx.coordinate(BASE_DOMAIN, BaseDim.DP)
    module = nn.Linear(4, 1, bias=False, device="cuda")
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(module, [])
    binding = ParameterBinding(runtime)
    accumulator = GradientAccumulator(dist_ctx, binding)

    # The ranks of one tensor-parallel group take the same samples.
    inputs = torch.full((3, 4), float(dp_rank + 1), device="cuda")
    weight = torch.tensor(3.0, device="cuda")
    losses = []

    def backward():
        losses.append(module(inputs).sum())
        losses[-1].backward()

    with binding.install():
        run_passes(binding.bound, module, backward)
        loss = losses[-1].detach()
        accumulator.add_loss_with_weight(loss / weight, weight)
        accumulator.finish()

        # The weights sum over the 4 data-parallel ranks, not over all 8 ranks.
        torch.testing.assert_close(module.weight.grad, inputs.sum(dim=0, keepdim=True) / (4 * weight))
