import math

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.parallel import distribute_parameters
from d9d.parallel.runtime import GradientBuckets, ParameterRuntime
from torch import nn
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor

from d9d_dev.parallel.runtime.helpers import TRAINING, entered, forward_pass, run_one_region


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
    runtime = ParameterRuntime(gradients=TRAINING)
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
    runtime = ParameterRuntime(gradients=TRAINING)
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
    runtime = ParameterRuntime(gradients=TRAINING)
    parameters = _parameters()
    runtime.register(parameters, [])

    with runtime.bind() as bound:
        binding = bound.module(parameters)
        # A backward pass inside the forward pass writes gradients outside the regions of a backward pass.
        with forward_pass(binding) as forward, entered(forward.enter(parameters)):
            _backward(parameters, use_optional=False)
        with pytest.raises(ValueError, match=r"wrote the gradients of the parameters \(\['used'\]\)"):
            bound.wait()

        # A pass that writes no weight gradients reduces nothing.
        bound.zero_grad()
        with entered(binding.start_backward_input().enter()):
            pass
        with pytest.raises(ValueError, match="did not reduce the parameter groups"):
            bound.wait()

        bound.zero_grad()
        with entered(binding.start_backward(final=True).enter()):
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
    backward = bound.module(model).start_backward(final=True)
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
    backward = bound.module(model).start_backward(final=True)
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


def _weights_in_input_pass(runtime, bound, model):
    _forward(bound, model, (model, model.first, model.second))
    # The first region of the backward pass is the last one of the forward pass.
    with entered(bound.module(model).start_backward_input().enter()):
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
            lambda runtime, bound, model: ParameterRuntime(gradients=GradientBuckets(local_size_mib=0)),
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
            lambda runtime, bound, model: bound.module(model).start_backward(final=True),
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
            _weights_in_input_pass,
            r"wrote the gradients of the parameters \(\['second.weight', 'second.bias'\]\)",
            id="weights_in_input_pass",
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
    runtime = ParameterRuntime(gradients=TRAINING)
    model = _Groups()
    runtime.register(model, [model.first, model.second])
    with runtime.bind() as bound, pytest.raises(ValueError, match=match):
        call(runtime, bound, model)


def _uneven_shard(dist_ctx):
    model = _place(dist_ctx, (DenseDim.DP_CP_SHARD,), [Shard(0)], [Replicate()], [Partial()])
    # Rank 0 holds 3 rows and rank 1 one row, while torch.chunk gives each of the 2 ranks 8 rows.
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]
    local = torch.zeros({0: 3, 1: 1}[mesh.get_local_rank()], 16, device="cuda")
    model.weight = nn.Parameter(
        DTensor.from_local(local, mesh, (Shard(0),), shape=torch.Size((16, 16)), stride=(16, 1))
    )
    return model


def _swapped(dist_ctx):
    model = _place(dist_ctx, (DenseDim.DP_CP_SHARD,), [Replicate()], [Replicate()], [Partial()])
    # The new parameter has the name, and so the region placements, of the placed one.
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]
    model.weight = nn.Parameter(distribute_tensor(torch.zeros(16, 16, device="cuda"), mesh, (Shard(1),)))
    return model


def _nested_shards(dist_ctx):
    dims = (DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD)
    model = _place(dist_ctx, dims, [Shard(0), Shard(0)], [Replicate(), Shard(0)], [Partial(), Shard(0)])
    # DTensor nests a plain Shard(0) of the gathered dimension first, so its gather does not give the rows of a region.
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[dims]
    model.weight = nn.Parameter(distribute_tensor(torch.zeros(16, 16, device="cuda"), mesh, (Shard(0), Shard(0))))
    return model


def _conflicting_ties(dist_ctx):
    model = nn.Module()
    model.first = _place(dist_ctx, (DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], [Partial()])
    model.second = _place(dist_ctx, (DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], [Replicate()])
    # A tie after the placement: the two modules mark the parameter differently.
    model.second.weight = model.first.weight
    return model


def _plain_after_placement(dist_ctx):
    model = _place(dist_ctx, (DenseDim.DP_REPLICATE,), [Replicate()], [Replicate()], [Partial()])
    model.weight = nn.Parameter(torch.zeros(16, 16, device="cuda"))
    return model


def _undeclared(dist_ctx):
    model = nn.Module()
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]
    model.weight = nn.Parameter(distribute_tensor(torch.zeros(16, 16, device="cuda"), mesh, (Shard(0),)))
    return model


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("build", "match"),
    [
        pytest.param(_uneven_shard, r"but torch.chunk gives", id="not_torch_chunk"),
        pytest.param(
            _swapped,
            r"placement \(Shard\(dim=1\)\), the compute placement \(Replicate\(\)\) and the compute gradient placement",
            id="swapped_parameter",
        ),
        pytest.param(_undeclared, r"parameter \(weight\) has no region placements", id="undeclared"),
        pytest.param(
            _nested_shards,
            r"placements \(\[Shard\(dim=0\), Shard\(dim=0\)\]\) of the parameter \(weight\) do not nest its shards",
            id="nested_shards",
        ),
        pytest.param(_conflicting_ties, r"hold the parameter \(first.weight\) mark different", id="conflicting_ties"),
        pytest.param(_plain_after_placement, r"parameter \(weight\) is not a DTensor, but", id="plain_after_placement"),
    ],
)
def test_bind_rejects_unsupported_placements(dist_ctx_factory, build, match):
    dist_ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=2)))
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(build(dist_ctx), [])
    with pytest.raises(ValueError, match=match):
        runtime.bind()


@pytest.mark.distributed
@pytest.mark.parametrize(
    ("dims", "placements", "compute_placements", "compute_grad_placements", "reduced"),
    [
        # Tensor parallelism without sequence parallelism: the tensor-parallel ranks compute the same gradients.
        (
            (DenseDim.DP_REPLICATE, DenseDim.TP),
            [Replicate(), Replicate()],
            [Replicate(), Replicate()],
            [Partial(), Replicate()],
            (DenseDim.DP_REPLICATE,),
        ),
        # With sequence parallelism, each tensor-parallel rank computes the part of its own tokens.
        (
            (DenseDim.DP_REPLICATE, DenseDim.TP),
            [Replicate(), Replicate()],
            [Replicate(), Replicate()],
            [Partial(), Partial()],
            (DenseDim.DP_REPLICATE, DenseDim.TP),
        ),
        # A kept shard with a negative dimension, which distribute_tensor() normalizes.
        (
            (DenseDim.DP_REPLICATE, DenseDim.TP),
            [Replicate(), Shard(-1)],
            [Replicate(), Shard(-1)],
            [Partial(), Shard(-1)],
            (DenseDim.DP_REPLICATE,),
        ),
        # A gathered shard with a negative dimension, which distribute_tensor() normalizes to Shard(0).
        (
            (DenseDim.DP_CP_SHARD, DenseDim.TP),
            [Shard(-2), Replicate()],
            [Replicate(), Replicate()],
            [Partial(), Replicate()],
            (DenseDim.DP_CP_SHARD,),
        ),
        # FSDP gathers the weight, and sequence parallelism sums its gradients along tp.
        (
            (DenseDim.DP_CP_SHARD, DenseDim.TP),
            [Shard(0), Replicate()],
            [Replicate(), Replicate()],
            [Partial(), Partial()],
            (DenseDim.DP_CP_SHARD, DenseDim.TP),
        ),
    ],
    ids=[
        "same_gradients",
        "partial_gradients",
        "kept_negative_shard",
        "gathered_negative_shard",
        "gathered_and_partial",
    ],
)
def test_bind_reduces_the_dimensions_with_partial_gradients(
    dist_ctx_factory, dims, placements, compute_placements, compute_grad_placements, reduced
):
    dist_ctx = dist_ctx_factory(
        DeviceMeshParameters(data_parallel=4, tensor_parallel=2, dense=DenseDomainConfig(data_parallel_shard=2))
    )
    model = _place(dist_ctx, dims, placements, compute_placements, compute_grad_placements)
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(model, [])
    with runtime.bind() as bound:
        run_one_region(bound, model, lambda: model.weight.sum().backward())
        ranks = math.prod(dist_ctx.dim_size(DENSE_DOMAIN, dim) for dim in reduced)
        local = model.weight.grad.to_local()
        torch.testing.assert_close(local, torch.full_like(local, float(ranks)))


def _place(dist_ctx, dims, placements, compute_placements, compute_grad_placements):
    model = nn.Module()
    model.weight = nn.Parameter(torch.zeros(16, 16, device="cuda"))
    distribute_parameters(
        model,
        dist_ctx.mesh_for(DENSE_DOMAIN)[dims],
        placements,
        compute_placements=compute_placements,
        compute_grad_placements=compute_grad_placements,
    )
    return model


@pytest.mark.local
def test_gradients_written_follows_the_passes_that_write_gradients():
    module = nn.Linear(4, 4, device="cuda")
    runtime = ParameterRuntime(gradients=TRAINING)
    runtime.register(module, [])
    inputs = torch.ones(2, 4, device="cuda", requires_grad=True)
    with runtime.bind() as bound:
        binding = bound.module(module)
        with forward_pass(binding) as forward, entered(forward.enter(module)):
            pass
        # An input pass writes no gradients.
        with entered(binding.start_backward_input().enter()):
            torch.autograd.grad(module(inputs).sum(), inputs)
        assert not bound.gradients_written

        run_one_region(bound, module, lambda: module(inputs).sum().backward())
        assert bound.gradients_written
        bound.zero_grad()
        assert not bound.gradients_written
