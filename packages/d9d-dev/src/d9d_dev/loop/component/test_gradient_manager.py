import pytest
import torch
from d9d.dist_context import BASE_DOMAIN, DATA_SHARD_DIMS, BaseDim, DeviceMeshParameters
from d9d.loop.component.gradient_manager import GradientManager
from d9d.loop.component.model_stage_factory import TrackedModules
from d9d.loop.component.parameter_binding import ParameterBinding
from d9d.loop.config import GradientManagerConfig
from d9d.parallel.runtime import BackwardKind, GradientBuckets, ParameterRuntime
from torch import nn

from d9d_dev.parallel.runtime.helpers import entered, forward_pass


def _binding(dist_ctx, module):
    runtime = ParameterRuntime(gather_dims=DATA_SHARD_DIMS, gradients=GradientBuckets(local_size_mib=32))
    runtime.register(module, [])
    tracked = TrackedModules(dist_ctx, {0: module}, lambda _name, _tensor: True)
    return tracked, ParameterBinding(runtime, tracked)


def _backward(binding, module, inputs):
    stage = binding.bound.module(module)
    with forward_pass(stage) as forward, entered(forward.enter(module)):
        pass
    with entered(stage.start_backward(BackwardKind.final).enter()):
        loss = module(inputs).sum()
        loss.backward()
    return loss.detach()


@pytest.mark.local
def test_install_cleans_up_after_error(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters())
    module = nn.Linear(4, 4, device="cuda")
    tracked, binding = _binding(dist_ctx, module)
    manager = GradientManager(dist_ctx, tracked, binding, GradientManagerConfig())

    with pytest.raises(RuntimeError, match="step failed"), manager.install(), binding.install():
        _backward(binding, module, torch.randn(2, 4, device="cuda"))
        raise RuntimeError("step failed")

    # The failed step closes the bound parameters, which clears the gradients.
    assert all(param.grad is None for param in module.parameters())

    # The next install binds again.
    with manager.install(), binding.install():
        pass


@pytest.mark.local
def test_sleep_releases_the_binding(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters())
    module = nn.Linear(4, 4, device="cuda")
    _, binding = _binding(dist_ctx, module)

    with binding.install():
        binding.offload(None)
        with pytest.raises(ValueError, match="not bound"):
            binding.stage_bindings()
        binding.onload(None)
        _backward(binding, module, torch.randn(2, 4, device="cuda"))
        binding.bound.wait()
        assert module.weight.grad is not None


@pytest.mark.distributed
def test_tensor_parallel_ranks_count_once(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=4, tensor_parallel=2))
    dp_rank = dist_ctx.coordinate(BASE_DOMAIN, BaseDim.DP)
    module = nn.Linear(4, 1, bias=False, device="cuda")
    tracked, binding = _binding(dist_ctx, module)
    manager = GradientManager(dist_ctx, tracked, binding, GradientManagerConfig())

    # The ranks of one tensor-parallel group take the same samples.
    inputs = torch.full((3, 4), float(dp_rank + 1), device="cuda")
    weight = torch.tensor(3.0, device="cuda")
    with manager.install(), binding.install():
        loss = _backward(binding, module, inputs)
        manager.add_loss_with_weight(loss / weight, weight)
        manager.sync_and_scale()

        # The weights sum over the 4 data-parallel ranks, not over all 8 ranks.
        torch.testing.assert_close(module.weight.grad, inputs.sum(dim=0, keepdim=True) / (4 * weight))
