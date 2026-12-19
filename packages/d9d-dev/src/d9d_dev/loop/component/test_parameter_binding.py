import pytest
import torch
from d9d.dist_context import DeviceMeshParameters
from d9d.loop.component.model_stage_factory import TrackedModules
from d9d.loop.component.parameter_binding import ParameterBinding
from d9d.parallel.runtime import BackwardKind
from torch import nn

from d9d_dev.parallel.runtime.helpers import entered, forward_pass, make_runtime


def _binding(dist_ctx):
    module = nn.Linear(4, 4, device="cuda")
    runtime = make_runtime()
    runtime.register(module, [])
    return module, ParameterBinding(runtime, TrackedModules(dist_ctx, {0: module}, lambda _name, _tensor: True))


def _step(binding, module):
    stage = binding.stage_bindings()[0]
    with forward_pass(stage) as forward, entered(forward.enter(module)):
        pass
    with entered(stage.start_backward(BackwardKind.final).enter()):
        module(torch.randn(2, 4, device="cuda")).sum().backward()
    binding.bound.wait()
    assert module.weight.grad is not None
    binding.bound.zero_grad()


@pytest.mark.local
def test_sleep_releases_the_binding(dist_ctx_factory):
    module, binding = _binding(dist_ctx_factory(DeviceMeshParameters()))
    with binding.install():
        _step(binding, module)
        binding.offload(None)
        with pytest.raises(ValueError, match="not bound"):
            binding.stage_bindings()
        binding.onload(None)
        _step(binding, module)


@pytest.mark.local
def test_wake_binds_only_while_installed(dist_ctx_factory):
    module, binding = _binding(dist_ctx_factory(DeviceMeshParameters()))
    # A job can sleep in its last step and wake after the loop, when the binding is no longer installed.
    with binding.install():
        binding.offload(None)
    binding.onload(None)
    with pytest.raises(ValueError, match="not bound"):
        binding.stage_bindings()

    # An install while asleep binds at the wake.
    with binding.install():
        _step(binding, module)
        binding.offload(None)
    with binding.install():
        with pytest.raises(ValueError, match="not bound"):
            binding.stage_bindings()
        binding.onload(None)
        _step(binding, module)
