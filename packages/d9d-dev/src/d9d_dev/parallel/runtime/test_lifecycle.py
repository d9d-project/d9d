import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.parallel.runtime import BackwardKind, GradientBuckets, ParameterRuntime
from torch import nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from d9d_dev.parallel.runtime.helpers import entered, forward_pass, make_runtime, run_one_region


def _parameters():
    return nn.ParameterDict(
        {"used": nn.Parameter(torch.ones(1, device="cuda")), "optional": nn.Parameter(torch.ones(1, device="cuda"))}
    )


def _backward(parameters, use_optional):
    loss = parameters["used"].sum()
    if use_optional:
        loss = loss + parameters["optional"].sum()
    loss.backward()


@pytest.mark.local
def test_wait_finishes_each_step_once():
    runtime = make_runtime()
    parameters = _parameters()
    calls = []

    def double_gradient(parameter):
        calls.append("double")
        parameter.grad.mul_(2)

    parameters["used"].register_post_accumulate_grad_hook(double_gradient)
    runtime.register(parameters, [])

    with runtime.bind() as bound:
        for step, use_optional in enumerate((False, True)):
            bound.zero_grad()
            run_one_region(bound, parameters, lambda use_optional=use_optional: _backward(parameters, use_optional))
            with pytest.raises(ValueError, match=r"already finished.*Call zero_grad\(\)"):
                bound.wait()

            assert len(calls) == step + 1
            torch.testing.assert_close(parameters["used"].grad, torch.full_like(parameters["used"], 2))
            # An unused parameter gets a zero gradient.
            expected = (
                torch.ones_like(parameters["optional"]) if use_optional else torch.zeros_like(parameters["optional"])
            )
            torch.testing.assert_close(parameters["optional"].grad, expected)
    # The with block closes the bound parameters, which drops the gradients.
    assert bound.closed
    assert parameters["used"].grad is None


@pytest.mark.local
def test_failed_hook_finishes_the_step():
    runtime = make_runtime()
    parameters = _parameters()
    calls = []

    def first(parameter):
        calls.append("first")
        parameter.grad.mul_(2)

    def fail(_parameter):
        calls.append("failed")
        raise RuntimeError("Injected hook failure.")

    parameters["used"].register_post_accumulate_grad_hook(first)
    failing_hook = parameters["used"].register_post_accumulate_grad_hook(fail)
    runtime.register(parameters, [])

    with runtime.bind() as bound:
        bound.zero_grad()
        with pytest.raises(RuntimeError, match="Injected hook failure"):
            run_one_region(bound, parameters, lambda: _backward(parameters, use_optional=False))
        # A retry must not run the first hook again.
        with pytest.raises(ValueError, match="already finished"):
            bound.wait()
        assert calls == ["first", "failed"]

        failing_hook.remove()
        bound.zero_grad()
        run_one_region(bound, parameters, lambda: _backward(parameters, use_optional=False))
        assert calls == ["first", "failed", "first"]


@pytest.mark.local
def test_wait_preconditions_can_be_corrected():
    runtime = make_runtime()
    parameters = _parameters()
    runtime.register(parameters, [])

    with runtime.bind() as bound:
        bound.zero_grad()
        binding = bound.module(parameters)
        # A backward pass inside the forward pass writes gradients outside the regions of a backward pass.
        with forward_pass(binding) as forward, entered(forward.enter(parameters)):
            _backward(parameters, use_optional=False)
        with pytest.raises(ValueError, match=r"wrote the gradients of the parameters \(\['used'\]\)"):
            bound.wait()

        # A pass that writes no weight gradients reduces nothing.
        bound.zero_grad()
        with entered(binding.start_backward(BackwardKind.inputs).enter()):
            pass
        with pytest.raises(ValueError, match="did not reduce the parameter groups"):
            bound.wait()

        bound.zero_grad()
        with entered(binding.start_backward(BackwardKind.final).enter()):
            _backward(parameters, use_optional=False)
        expected = parameters["used"].grad
        parameters["used"].grad = torch.empty_like(expected)
        with pytest.raises(ValueError, match="was replaced"):
            bound.wait()

        parameters["used"].grad = expected
        bound.wait()
        torch.testing.assert_close(parameters["used"].grad, torch.ones_like(parameters["used"]))


class _Groups(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4, device="cuda")
        self.second = nn.Linear(4, 4, device="cuda")


def _forward(bound, model, roots):
    with forward_pass(bound.module(model)) as forward:
        for root in roots:
            with entered(forward.enter(root)):
                pass


def _change_order(runtime, bound, model):
    _forward(bound, model, (model, model.first, model.second))
    _forward(bound, model, (model, model.second, model.first))


def _step(bound, model):
    _forward(bound, model, (model, model.first, model.second))
    backward = bound.module(model).start_backward(BackwardKind.final)
    for _ in range(3):
        with entered(backward.enter()):
            pass
    return backward


def _enter_before_exit(runtime, bound, model):
    forward = bound.module(model).start_forward()
    forward.enter(model)
    forward.enter(model.first)


def _zero_grad_with_open_region(runtime, bound, model):
    region = bound.module(model).start_forward().enter(model)
    try:
        bound.zero_grad()
    finally:
        region.exit()


def _exit_twice(runtime, bound, model):
    region = bound.module(model).start_forward().enter(model)
    region.exit()
    region.exit()


def _wait_after_failed_backward(runtime, bound, model):
    _forward(bound, model, (None, model, model.first, model.second))
    backward = bound.module(model).start_backward(BackwardKind.final)
    for _ in range(3):
        with entered(backward.enter()):
            pass
    # The pass already reduced every bucket when its last region, which has no group, raises.
    backward.enter().exit(RuntimeError("Injected failure."))
    bound.wait()


def _exit_after_close(runtime, bound, model):
    region = bound.module(model).start_forward().enter(model)
    bound.close()
    region.exit()


def _finish_after_failed_region(runtime, bound, model):
    forward = bound.module(model).start_forward()
    forward.enter(model).exit(RuntimeError("Injected failure."))
    forward.finish()


def _enter_after_finish(runtime, bound, model):
    forward = bound.module(model).start_forward()
    for root in (model, model.first, model.second):
        forward.enter(root).exit()
    forward.finish()
    forward.enter(model)


def _weights_in_inputs_pass(runtime, bound, model):
    _forward(bound, model, (model, model.first, model.second))
    # The first region of the backward pass is the last one of the forward pass.
    with entered(bound.module(model).start_backward(BackwardKind.inputs).enter()):
        model.second(torch.ones(1, 4, device="cuda")).sum().backward()


def _hook_drops_the_gradient(runtime, bound, model):
    def drop(param):
        param.grad = None

    model.first.weight.register_post_accumulate_grad_hook(drop)
    _step(bound, model)
    bound.wait()


def _region_after_the_last(runtime, bound, model):
    with entered(_step(bound, model).enter()):
        pass


def _second_final_pass(runtime, bound, model):
    _step(bound, model)
    _step(bound, model)


def _use_parameters_after_rebind(runtime, bound, model):
    binding = bound.module(model)
    bound.close()
    with runtime.bind():
        binding.start_forward()


def _register_with_roots(runtime, bound, roots):
    other = nn.Sequential(nn.Linear(4, 4))
    bound.close()
    runtime.register(other, roots(other))


def _bind_again(runtime, bound, model):
    bound.close()
    runtime.bind()


def _tie_across_modules(runtime, bound, model):
    other = nn.Linear(4, 4, device="cuda")
    other.weight = model.first.weight
    bound.close()
    runtime.register(other, [])
    runtime.bind()


def _without_grad_dtype(runtime, bound, model):
    model.first.weight.grad_dtype = None
    _bind_again(runtime, bound, model)


def _step_after_close(runtime, bound, model):
    bound.close()
    # A second close does nothing.
    bound.close()
    bound.zero_grad()


@pytest.mark.local
@pytest.mark.parametrize(
    ("call", "match"),
    [
        pytest.param(
            lambda runtime, bound, model: ParameterRuntime(gather_dims=(), gradients=GradientBuckets(local_size_mib=0)),
            r"local_size_mib \(0\) must be positive",
            id="bucket_size",
        ),
        pytest.param(
            lambda runtime, bound, model: bound.module(nn.Linear(4, 4)),
            r"module \(Linear\) is not registered",
            id="unknown_module",
        ),
        pytest.param(
            lambda runtime, bound, model: _forward(bound, model, (nn.Linear(4, 4),)),
            r"module \(Linear\) is not the root of a parameter group",
            id="unknown_group",
        ),
        pytest.param(
            lambda runtime, bound, model: _forward(bound, model, (model, model.first)),
            r"omitted the parameters",
            id="omitted",
        ),
        pytest.param(
            _change_order,
            r"enters the group \(second\) at the region \(1\), but the recorded order is "
            r"\(\['_Groups #0', 'first', 'second'\]\)",
            id="changed_order",
        ),
        pytest.param(
            lambda runtime, bound, model: bound.module(model).start_backward(BackwardKind.final),
            r"no recorded order",
            id="backward_before_forward",
        ),
        pytest.param(_region_after_the_last, r"already ran all its regions", id="region_after_the_last"),
        pytest.param(_enter_before_exit, r"previous region of this pass .* is still open", id="enter_before_exit"),
        pytest.param(_zero_grad_with_open_region, r"has open regions \(1\)", id="zero_grad_with_open_region"),
        pytest.param(_exit_twice, r"region already exited", id="exit_twice"),
        pytest.param(_wait_after_failed_backward, r"raised, so its gradients are partial", id="wait_after_failure"),
        pytest.param(_exit_after_close, r"belong to a closed bind", id="exit_after_close"),
        pytest.param(_finish_after_failed_region, r"Pass its error to finish\(\)", id="finish_after_failure"),
        pytest.param(_enter_after_finish, r"This pass of the module \(_Groups #0\) ended", id="enter_after_finish"),
        pytest.param(
            _weights_in_inputs_pass,
            r"wrote the gradients of the parameters \(\['second.weight', 'second.bias'\]\)",
            id="weights_in_inputs_pass",
        ),
        pytest.param(_second_final_pass, r"already reduced the gradients", id="second_final_pass"),
        pytest.param(
            _hook_drops_the_gradient,
            r"set the gradient of the parameter \(first.weight\) to None",
            id="hook_drops_gradient",
        ),
        pytest.param(
            lambda runtime, bound, model: runtime.register(nn.Linear(4, 4), []),
            r"Close the BoundParameters first",
            id="register_while_bound",
        ),
        pytest.param(
            lambda runtime, bound, model: runtime.bind(),
            r"already bound. Close the BoundParameters first",
            id="bind_twice",
        ),
        pytest.param(
            lambda runtime, bound, model: (bound.close(), runtime.register(model, [])),
            r"already registered",
            id="register_twice",
        ),
        pytest.param(_tie_across_modules, r"Place tied parameters in one registered module", id="tied_across_modules"),
        pytest.param(_without_grad_dtype, r"has grad_dtype None", id="without_grad_dtype"),
        pytest.param(
            lambda runtime, bound, model: bound.scale_grads(torch.ones((), device="cuda")),
            r"Call wait\(\) before scale_grads\(\)",
            id="scale_before_wait",
        ),
        pytest.param(_use_parameters_after_rebind, r"belong to a closed bind", id="parameters_after_rebind"),
        pytest.param(_step_after_close, r"bound parameters are closed. Call bind\(\) again", id="step_after_close"),
        pytest.param(
            lambda runtime, bound, model: _register_with_roots(runtime, bound, lambda other: [model.first]),
            r"is not a submodule of the module",
            id="foreign_root",
        ),
        pytest.param(
            lambda runtime, bound, model: _register_with_roots(runtime, bound, lambda other: [other]),
            r"is not a submodule of the module",
            id="module_as_root",
        ),
        pytest.param(
            lambda runtime, bound, model: _register_with_roots(runtime, bound, lambda other: [other[0], other[0]]),
            r"is repeated",
            id="repeated_root",
        ),
    ],
)
def test_runtime_rejects_misuse(call, match):
    runtime = make_runtime()
    model = _Groups()
    runtime.register(model, [model.first, model.second])
    with runtime.bind() as bound, pytest.raises(ValueError, match=match):
        call(runtime, bound, model)


def _uneven_shard(mesh):
    # Rank 0 holds 3 rows and rank 1 one row, while torch.chunk gives every rank 2 rows.
    rows = {0: 3, 1: 1}.get(mesh.get_local_rank(), 2)
    local = torch.zeros(rows, 16, device="cuda")
    return DTensor.from_local(local, mesh, (Shard(0),), shape=torch.Size((16, 16)), stride=(16, 1))


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("shard", "match"),
    [
        pytest.param(
            lambda dist_ctx: _distribute(dist_ctx, (DenseDim.DP_CP_SHARD,), (Shard(1),)),
            r"cannot gather",
            id="not_shard_0",
        ),
        pytest.param(
            lambda dist_ctx: _distribute(dist_ctx, (DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD), (Shard(0), Shard(0))),
            r"along a gather dimension and along another mesh dimension",
            id="gather_and_other_dimension",
        ),
        pytest.param(
            lambda dist_ctx: _uneven_shard(dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]),
            r"but torch.chunk gives",
            id="not_torch_chunk",
        ),
    ],
)
def test_bind_rejects_shards_that_it_cannot_gather(dist_ctx_factory, shard, match):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    model = nn.Module()
    model.weight = nn.Parameter(shard(dist_ctx))
    runtime = make_runtime()
    runtime.register(model, [])
    with pytest.raises(ValueError, match=match):
        runtime.bind()


def _distribute(dist_ctx, dims, placements):
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[dims]
    return distribute_tensor(torch.zeros(16, 16, device="cuda"), mesh, placements)
