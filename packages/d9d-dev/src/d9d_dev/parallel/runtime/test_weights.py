import pytest
import torch
from d9d.offload import offload_tensor, onload_tensor
from d9d.parallel.runtime import ParameterRuntime
from torch import nn

from d9d_dev.parallel.runtime.helpers import (
    MESHES,
    TRAINING,
    entered,
    forward_pass,
    place_hsdp,
    run_one_region,
)

_INPUTS = (1, 16)


def _forward(bound, model, training):
    regions, hidden = [], torch.ones(_INPUTS, device="cuda")
    with forward_pass(bound.module(model)) as forward:
        for index, layer in enumerate(model):
            # A graph per region, so that the backward pass can run region by region.
            region_inputs = hidden.detach().requires_grad_(training and index > 0)
            with entered(forward.enter(layer)):
                hidden = layer(region_inputs)
            regions.append((region_inputs, hidden))
    return regions


def _write_weights(model):
    for layer in model:
        layer.weight.data.fill_(2)


# Each trigger writes the sharded weights at a point where a checkpoint load or an optimizer step can write them, and
# returns the bound parameters that the next forward pass uses.
def _after_rebind(runtime, bound, model, training):
    bound.close()
    bound = runtime.bind()
    _write_weights(model)
    return bound


def _after_pass(runtime, bound, model, training):
    _write_weights(model)
    return bound


def _after_failed_pass(runtime, bound, model, training):
    # The first region prefetches the weights of the second one before it raises.
    with (
        pytest.raises(RuntimeError, match="Injected"),
        forward_pass(bound.module(model)) as forward,
        entered(forward.enter(model[0])),
    ):
        raise RuntimeError("Injected failure.")
    _write_weights(model)
    return bound


def _after_offload(runtime, bound, model, training):
    # The offload swaps the local data of the sharded parameters.
    for layer in model:
        offloaded = offload_tensor(layer.weight, pin_memory=False)
        onload_tensor(layer.weight, offloaded, device=torch.device("cuda"))
    _write_weights(model)
    return bound


def _before_zero_grad(runtime, bound, model, training):
    # An evaluation can run before zero_grad().
    _write_weights(model)
    bound.zero_grad()
    return bound


def _after_wait(runtime, bound, model, training):
    with torch.set_grad_enabled(training):
        regions = _forward(bound, model, training)
        backward = bound.module(model).start_backward(final=True)
        grad = torch.ones_like(regions[-1][1])
        for region_inputs, outputs in reversed(regions):
            with entered(backward.enter()):
                if training:
                    torch.autograd.backward(outputs, grad)
            grad = region_inputs.grad
    bound.wait()
    _write_weights(model)
    return bound


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "trigger",
    [_after_rebind, _after_pass, _after_failed_pass, _after_offload, _before_zero_grad, _after_wait],
    ids=["rebind", "pass", "failed_pass", "offload", "zero_grad", "wait"],
)
def test_groups_read_new_sharded_weights(dist_ctx_factory, mesh, training, trigger):
    # Two groups, so that the first region prefetches the weights of the second one.
    model = nn.Sequential(nn.Linear(16, 16, bias=False, device="cuda"), nn.Linear(16, 17, bias=False, device="cuda"))
    place_hsdp(model, dist_ctx_factory(mesh))
    runtime = ParameterRuntime(gradients=TRAINING if training else None)
    runtime.register(model, [model[0], model[1]])
    bound = runtime.bind()
    try:
        with torch.no_grad():
            _forward(bound, model, training)
        bound = trigger(runtime, bound, model, training)
        with torch.no_grad():
            actual = _forward(bound, model, training)[-1][1]
        torch.testing.assert_close(actual, torch.full_like(actual, 1024))
    finally:
        bound.close()


class _TiedGroups(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4, bias=False, device="cuda")
        self.second = nn.Linear(4, 4, bias=False, device="cuda")
        self.second.weight = self.first.weight


class _AliasGroup(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale


class _AliasModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(4, 4, device="cuda"))
        # The group holds the parameter that the module owns, as a shared embedding of a head does.
        self.alias = _AliasGroup(self.scale)


def _aliases():
    module = nn.Module()
    module.first = nn.Parameter(torch.ones(4, 4, device="cuda"))
    module.second = module.first
    return module, [], [(module, lambda: (module.first, module.second))]


def _tied_groups():
    model = _TiedGroups()

    def uses():
        return model.first.weight, model.second.weight

    return model, [model.first, model.second], [(model.first, uses), (model.second, uses)]


def _alias_group():
    model = _AliasModel()
    return model, [model.alias], [(model.alias, lambda: (model.alias.scale, model.scale))]


@pytest.mark.local
@pytest.mark.parametrize("build", [_aliases, _tied_groups, _alias_group], ids=["aliases", "tied_groups", "alias_group"])
def test_one_parameter_has_one_unsharded_parameter(build):
    model, roots, uses = build()
    originals = {id(param): param for param in model.parameters()}
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(model, roots)
    with runtime.bind() as bound:
        # The optimizer writes the sharded parameter, and every group that uses it must see the write.
        for param in originals.values():
            param.data.fill_(2)
        with forward_pass(bound.module(model)) as forward:
            for root, owners in uses:
                region = forward.enter(root)
                with entered(region):
                    param, *others = owners()
                    # The region computes with the unsharded parameter, which every owner holds.
                    assert id(param) not in originals
                    assert any(param is unsharded for unsharded in region.unsharded_parameters)
                    assert all(other is param for other in others)
                    assert torch.equal(param, torch.full_like(param, 2))
        assert {id(param): param for param in model.parameters()} == originals


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_close_frees_what_bind_allocated(dist_ctx_factory, mesh):
    model = nn.Linear(1024, 1024, device="cuda")
    place_hsdp(model, dist_ctx_factory(mesh))
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(model, [])
    allocated = torch.cuda.memory_allocated()
    for _ in range(3):
        with runtime.bind() as bound:
            run_one_region(bound, model, lambda: model(torch.ones(2, 1024, device="cuda")).sum().backward())
        assert torch.cuda.memory_allocated() == allocated


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_backward_pass_frees_its_gradient_buffers(dist_ctx_factory, mesh):
    model = nn.Linear(1024, 1024, device="cuda")
    place_hsdp(model, dist_ctx_factory(mesh))
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(model, [])
    with runtime.bind() as bound:
        binding = bound.module(model)
        with forward_pass(binding) as forward, entered(forward.enter(model)):
            pass
        allocated = torch.cuda.memory_allocated()
        # The forward passes that follow a pass that is not final, e.g. in 1F1B, must not keep its gradient buffers.
        with entered(binding.start_backward(final=False).enter()):
            model(torch.ones(2, 1024, device="cuda")).sum().backward()
        assert torch.cuda.memory_allocated() == allocated
