import pytest
import torch
import torch.distributed as dist
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DeviceMeshParameters
from d9d.parallel.runtime import BackwardKind
from torch import nn
from torch.distributed.tensor import Shard

from d9d_dev.nn.helper.tolerances import forward_tolerance_for
from d9d_dev.parallel.runtime.helpers import (
    MESHES,
    distribute_parameters,
    entered,
    forward_pass,
    local_grad,
    local_part,
    make_runtime,
    place_hsdp,
    run_one_region,
)


def _inputs(rank):
    return torch.arange(64, dtype=torch.float32, device="cuda").view(4, 16) * ((rank + 1) / 64)


class _MixedWeights(nn.Module):
    def __init__(self, out_features):
        super().__init__()
        self.full = nn.Parameter(torch.full((out_features, 16), 0.01, device="cuda", dtype=torch.float32))
        self.low = nn.Parameter(torch.full((out_features, 16), 0.01, device="cuda", dtype=torch.bfloat16))

    def forward(self, inputs):
        return inputs @ self.full.T + (inputs.bfloat16() @ self.low.T).float()


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("out_features", [3, 17], ids=["fewer_rows_than_ranks", "uneven_rows"])
def test_gradients_match_one_device(dist_ctx_factory, mesh, out_features):
    dist_ctx = dist_ctx_factory(mesh)
    model = _MixedWeights(out_features)
    reference = _MixedWeights(out_features)
    place_hsdp(model, dist_ctx)
    for param in (*model.parameters(), *reference.parameters()):
        param.grad_dtype = torch.float32
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        bound.zero_grad()
        run_one_region(bound, model, lambda: model(_inputs(dist.get_rank())).square().sum().backward())
        for rank in range(dist.get_world_size()):
            reference(_inputs(rank)).square().sum().backward()
        # The bf16 half of the model rounds its products, so the gradients match only to bf16 tolerances.
        tolerance = forward_tolerance_for(torch.bfloat16)
        for param, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(
                local_grad(param), local_part(param, expected.grad), atol=tolerance.atol, rtol=tolerance.rtol
            )


def _hooked_linear(dist_ctx):
    model = nn.Linear(16, 17, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.fill_(0.01)
    reference = nn.Linear(16, 17, bias=False, device="cuda")
    reference.load_state_dict(model.state_dict())
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, [])
    return model, reference, runtime


def _step(bound, model):
    bound.zero_grad()
    run_one_region(bound, model, lambda: model(_inputs(dist.get_rank())).square().sum().backward())


def _double(param):
    param.grad.mul_(2)


def _replace_by_double(param):
    param.grad = param.grad * 2


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("hook", [_double, _replace_by_double], ids=["in_place", "replacing"])
def test_post_accumulate_hooks_see_the_reduced_shard(dist_ctx_factory, mesh, hook):
    model, reference, runtime = _hooked_linear(dist_ctx_factory(mesh))
    seen = []
    model.weight.register_post_accumulate_grad_hook(lambda param: seen.append(local_grad(param).clone()))
    model.weight.register_post_accumulate_grad_hook(hook)
    for rank in range(dist.get_world_size()):
        reference(_inputs(rank)).square().sum().backward()
    expected = local_part(model.weight, reference.weight.grad)
    with runtime.bind() as bound:
        _step(bound, model)
        # The hooks run once on the sharded parameter, after the gradient is summed over all ranks.
        assert len(seen) == 1
        torch.testing.assert_close(seen[0], expected)
        # A replaced gradient lands in the bucket, so scale_grads() still reaches it.
        bound.scale_grads(torch.tensor(0.5, device="cuda"))
        torch.testing.assert_close(local_grad(model.weight), expected)


def _drop(param):
    param.grad = None


@pytest.mark.local
def test_hook_that_drops_the_gradient_is_rejected():
    model = nn.Linear(4, 4, bias=False, device="cuda")
    model.weight.register_post_accumulate_grad_hook(_drop)
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound, pytest.raises(ValueError, match="to None"):
        bound.zero_grad()
        run_one_region(bound, model, lambda: model(torch.ones(2, 4, device="cuda")).sum().backward())


class _ConditionalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4, bias=False, device="cuda")
        self.head = nn.Linear(4, 4, bias=False, device="cuda")
        self.use_head = True

    def forward(self, inputs):
        outputs = self.body(inputs)
        return self.head(outputs) if self.use_head else outputs


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
def test_unused_parameters_get_zero_gradients(dist_ctx_factory, mesh):
    dist_ctx = dist_ctx_factory(mesh)
    model = _ConditionalHead()
    reference = _ConditionalHead()
    reference.load_state_dict(model.state_dict())
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        # The first step uses the head on rank 0 only, the second step on no rank. As in the gradient synchronizer,
        # a parameter gets the sum of the ranks that used it, and zeros if none did.
        for uses_head in ([True] + [False] * 7, [False] * 8):
            model.use_head = uses_head[dist.get_rank()]
            bound.zero_grad()
            run_one_region(bound, model, lambda: model(torch.ones(2, 4, device="cuda")).sum().backward())

            reference.zero_grad()
            for use_head in uses_head:
                reference.use_head = use_head
                reference(torch.ones(2, 4, device="cuda")).sum().backward()
            for param, expected in zip(model.parameters(), reference.parameters(), strict=True):
                full = torch.zeros_like(expected) if expected.grad is None else expected.grad
                torch.testing.assert_close(local_grad(param), local_part(param, full))


@pytest.mark.distributed
def test_layer_sharded_parameter_keeps_the_rows_of_each_rank(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8))
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE]
    model = nn.Linear(4, 8 * 4, bias=False, device="cuda")
    # Shard(0) outside the data shard dimensions: each rank holds its own rows, as expert parallelism does.
    distribute_parameters(model, mesh, (Shard(0),))
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        bound.zero_grad()

        def _backward():
            if dist.get_rank() == 0:
                model(torch.ones(2, 4, device="cuda")).sum().backward()

        run_one_region(bound, model, _backward)
        # Only rank 0 used its rows, and the runtime leaves the rows of a layer-sharded parameter to their rank.
        expected = 2.0 if dist.get_rank() == 0 else 0.0
        torch.testing.assert_close(local_grad(model.weight), torch.full_like(model.weight.to_local(), expected))


@pytest.mark.local
def test_post_accumulate_hook_can_remove_itself():
    model = nn.Linear(4, 4, bias=False, device="cuda")
    calls = []
    handles = []

    def first(_param):
        calls.append("first")
        handles[0].remove()

    handles.append(model.weight.register_post_accumulate_grad_hook(first))
    model.weight.register_post_accumulate_grad_hook(lambda _param: calls.append("second"))
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        for _ in range(2):
            bound.zero_grad()
            run_one_region(bound, model, lambda: model(torch.ones(2, 4, device="cuda")).sum().backward())
        assert calls == ["first", "second", "second"]


@pytest.mark.local
@pytest.mark.filterwarnings("ignore:Using backward\\(\\) with create_graph=True")
def test_backward_that_replaces_gradients_is_rejected():
    model = nn.Linear(4, 4, bias=False, device="cuda")
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        bound.zero_grad()
        # With create_graph=True, autograd replaces the gradient instead of adding into the buffer of the runtime.
        with pytest.raises(ValueError, match=r"\(weight\) was replaced during the backward pass"):
            run_one_region(
                bound,
                model,
                lambda: model(torch.ones(2, 4, device="cuda")).square().sum().backward(create_graph=True),
            )


@pytest.mark.distributed
@pytest.mark.filterwarnings("ignore:Using backward\\(\\) with create_graph=True")
def test_failed_reduction_stops_the_backward_pass(dist_ctx_factory):
    dist_ctx = dist_ctx_factory(MESHES[0])
    model = nn.Sequential(nn.Linear(16, 16, bias=False, device="cuda"), nn.Linear(16, 16, bias=False, device="cuda"))
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, [model[0], model[1]])
    with runtime.bind() as bound:
        bound.zero_grad()
        parameters = bound.parameters(model)
        with forward_pass(parameters) as forward:
            for layer in model:
                with entered(forward.enter(layer)):
                    pass
        backward = parameters.backward(BackwardKind.final)
        # With create_graph=True, autograd replaces the gradient, so the reduction after the region raises.
        with pytest.raises(ValueError, match=r"was replaced during the backward pass"), entered(backward.enter()):
            model[1](_inputs(dist.get_rank())).square().sum().backward(create_graph=True)
        with pytest.raises(ValueError, match=r"A region of this backward pass .* raised"), entered(backward.enter()):
            pass


@pytest.mark.distributed
@pytest.mark.parametrize("mesh", MESHES)
@pytest.mark.parametrize("failure", ["inside_region", "after_reduction", "weights_in_inputs_pass"])
def test_zero_grad_recovers_from_a_failed_backward(dist_ctx_factory, mesh, failure):
    dist_ctx = dist_ctx_factory(mesh)
    model = nn.Linear(16, 17, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.fill_(0.01)
    reference = nn.Linear(16, 17, bias=False, device="cuda")
    reference.load_state_dict(model.state_dict())
    place_hsdp(model, dist_ctx)
    runtime = make_runtime()
    runtime.register(model, [])
    with runtime.bind() as bound:
        bound.zero_grad()
        parameters = bound.parameters(model)
        with forward_pass(parameters) as forward, entered(forward.enter(model)):
            pass
        # A pass of the kind inputs must not write weight gradients, so the full backward() in it fails.
        backward = parameters.backward(
            BackwardKind.inputs if failure == "weights_in_inputs_pass" else BackwardKind.final
        )
        with pytest.raises((RuntimeError, ValueError), match=r"Injected|wrote the gradients"):
            with entered(backward.enter()):
                model(_inputs(dist.get_rank())).square().sum().backward()
                if failure == "inside_region":
                    raise RuntimeError("Injected failure inside the region.")
            raise RuntimeError("Injected failure before wait().")

        # Without zero_grad(), a retry would add to the partial, stray or already summed gradients.
        retries = [lambda: entered(parameters.backward(BackwardKind.final).enter())]
        if failure != "after_reduction":
            retries.append(lambda: entered(backward.enter()))
        for retry in retries:
            with pytest.raises(ValueError, match=r"zero_grad\(\)"), retry():
                pass

        bound.zero_grad()
        run_one_region(bound, model, lambda: model(_inputs(dist.get_rank())).square().sum().backward())
        for rank in range(dist.get_world_size()):
            reference(_inputs(rank)).square().sum().backward()
        torch.testing.assert_close(local_grad(model.weight), local_part(model.weight, reference.weight.grad))
