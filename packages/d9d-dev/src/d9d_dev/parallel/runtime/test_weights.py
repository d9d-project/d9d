import pytest
import torch
from d9d.offload import offload_tensor, onload_tensor
from d9d.parallel.runtime import BackwardKind
from torch import nn

from d9d_dev.parallel.runtime.helpers import MESHES, entered, forward_pass, make_runtime, place_hsdp, run_one_region


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("trigger", ["rebind", "pass", "offload", "zero_grad", "wait"])
def test_groups_read_new_sharded_weights(dist_ctx_factory, mesh, training, trigger):
    dist_ctx = dist_ctx_factory(mesh)
    model = nn.Linear(16, 17, bias=False, device="cuda")
    place_hsdp(model, dist_ctx)
    runtime = make_runtime(training=training)
    runtime.register(model, [])
    inputs = torch.ones((1, 16), device="cuda")

    def _forward():
        with torch.no_grad(), forward_pass(bound.parameters(model)) as forward, entered(forward.enter(model)):
            return model(inputs)

    bound = runtime.bind()
    try:
        _forward()
        # A checkpoint load writes the weights after bind() or after a pass. The optimizer writes them after wait(), and
        # an evaluation can run before zero_grad().
        match trigger:
            case "rebind":
                bound.close()
                bound = runtime.bind()
                model.weight.data.fill_(2)
            case "pass":
                model.weight.data.fill_(2)
            case "offload":
                # The offload swaps the local data of the sharded parameter.
                offloaded = offload_tensor(model.weight, pin_memory=False)
                onload_tensor(model.weight, offloaded, device=torch.device("cuda"))
                model.weight.data.fill_(2)
            case "zero_grad":
                model.weight.data.fill_(2)
                bound.zero_grad()
            case "wait":
                run_one_region(bound, model, lambda: model(inputs).sum().backward() if training else None)
                model.weight.data.fill_(2)
        actual = _forward()
        torch.testing.assert_close(actual, torch.full_like(actual, 32))
    finally:
        bound.close()


@pytest.mark.distributed
def test_failed_forward_pass_drops_prefetched_weights(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(MESHES[0])
    model = nn.Sequential(nn.Linear(16, 16, bias=False, device="cuda"), nn.Linear(16, 17, bias=False, device="cuda"))
    place_hsdp(model, dist_ctx)
    runtime = make_runtime(training=False)
    runtime.register(model, [model[0], model[1]])
    inputs = torch.ones((1, 16), device="cuda")

    def _forward():
        with forward_pass(bound.parameters(model)) as forward:
            hidden = inputs
            for layer in model:
                with entered(forward.enter(layer)):
                    hidden = layer(hidden)
            return hidden

    with torch.no_grad(), runtime.bind() as bound:
        _forward()
        # The first region prefetches the weights of the second one before it raises.
        with (
            pytest.raises(RuntimeError, match="stop"),
            forward_pass(bound.parameters(model)) as forward,
            entered(forward.enter(model[0])),
        ):
            raise RuntimeError("stop")
        for layer in model:
            layer.weight.data.fill_(2)
        actual = _forward()
    torch.testing.assert_close(actual, torch.full_like(actual, 1024))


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
    runtime = make_runtime()
    runtime.register(model, roots)
    with runtime.bind() as bound:
        # The optimizer writes the sharded parameter, and every group that uses it must see the write.
        for param in originals.values():
            param.data.fill_(2)
        with forward_pass(bound.parameters(model)) as forward:
            for root, owners in uses:
                with entered(forward.enter(root)):
                    param, *others = owners()
                    # The region computes with the unsharded parameter, which every owner holds.
                    assert id(param) not in originals
                    assert all(other is param for other in others)
                    assert torch.equal(param, torch.full_like(param, 2))
        assert {id(param): param for param in model.parameters()} == originals


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_close_frees_what_bind_allocated(dist_ctx_factory, mesh):
    model = nn.Linear(1024, 1024, device="cuda")
    place_hsdp(model, dist_ctx_factory(mesh))
    runtime = make_runtime()
    runtime.register(model, [])
    allocated = torch.cuda.memory_allocated()
    for _ in range(3):
        with runtime.bind() as bound:
            bound.zero_grad()
            run_one_region(bound, model, lambda: model(torch.ones(2, 1024, device="cuda")).sum().backward())
        assert torch.cuda.memory_allocated() == allocated


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_backward_pass_frees_its_gradient_buffers(dist_ctx_factory, mesh):
    model = nn.Linear(1024, 1024, device="cuda")
    place_hsdp(model, dist_ctx_factory(mesh))
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        bound.zero_grad()
        parameters = bound.parameters(model)
        with forward_pass(parameters) as forward, entered(forward.enter(model)):
            pass
        allocated = torch.cuda.memory_allocated()
        # The forward passes that follow an intermediate pass, e.g. in 1F1B, must not keep its gradient buffers.
        with entered(parameters.backward(BackwardKind.intermediate).enter()):
            model(torch.ones(2, 1024, device="cuda")).sum().backward()
        assert torch.cuda.memory_allocated() == allocated
