import pytest
import torch
from d9d.loop.component.parameter_binding import ParameterBinding
from d9d.parallel.runtime import ParameterRuntime
from torch import nn

from d9d_dev.parallel.runtime.helpers import TRAINING, run_passes


def _binding():
    module = nn.Linear(4, 4, device="cuda")
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(module, [])
    return module, ParameterBinding(runtime)


def _passes(binding, module):
    run_passes(binding.bound, module, lambda: module(torch.randn(2, 4, device="cuda")).sum().backward())


def _step(binding, module):
    _passes(binding, module)
    binding.bound.wait()
    assert module.weight.grad is not None
    binding.bound.zero_grad()


@pytest.mark.local
def test_sleep_releases_the_binding():
    module, binding = _binding()
    with binding.install():
        _step(binding, module)
        binding.offload(None)
        with pytest.raises(RuntimeError, match="not bound"):
            _ = binding.bound
        binding.onload(None)
        _step(binding, module)


@pytest.mark.local
def test_wake_binds_only_while_installed():
    module, binding = _binding()
    # A job can sleep in its last step and wake after the loop, when the binding is no longer installed.
    with binding.install():
        binding.offload(None)
    binding.onload(None)
    with pytest.raises(RuntimeError, match="not bound"):
        _ = binding.bound

    # An install while asleep binds at the wake.
    with binding.install():
        _step(binding, module)
        binding.offload(None)
    with binding.install():
        with pytest.raises(RuntimeError, match="not bound"):
            _ = binding.bound
        binding.onload(None)
        _step(binding, module)


@pytest.mark.local
def test_install_closes_the_binding_after_an_error():
    module, binding = _binding()
    with pytest.raises(RuntimeError, match="step failed"), binding.install():
        _passes(binding, module)
        raise RuntimeError("step failed")

    # The failed step closes the bound parameters, which clears the gradients.
    assert all(param.grad is None for param in module.parameters())
    # The next install binds again.
    with binding.install():
        _step(binding, module)


def _offload_mid_step(binding, module):
    with binding.install():
        _passes(binding, module)
        binding.offload(None)


def _offload_twice(binding, module):
    with binding.install():
        binding.offload(None)
        binding.offload(None)


def _offload_not_installed(binding, module):
    binding.offload(None)


def _onload_awake(binding, module):
    with binding.install():
        binding.onload(None)


@pytest.mark.local
@pytest.mark.parametrize(
    ("misuse", "match"),
    [
        pytest.param(_offload_mid_step, "step holds gradients", id="offload_mid_step"),
        pytest.param(_offload_twice, "already offloaded", id="offload_twice"),
        pytest.param(_offload_not_installed, "must be installed", id="offload_not_installed"),
        pytest.param(_onload_awake, "not offloaded", id="onload_awake"),
    ],
)
def test_offload_rejects_misuse(misuse, match):
    module, binding = _binding()
    with pytest.raises(RuntimeError, match=match):
        misuse(binding, module)
