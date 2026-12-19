from collections.abc import Callable, Generator
from contextlib import contextmanager

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DistributedContext
from d9d.parallel.runtime import (
    BackwardKind,
    BoundParameters,
    ForwardPass,
    GradientBuckets,
    ModuleBinding,
    ParameterRuntime,
    Region,
)
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard, distribute_tensor

from d9d_dev.models.meshes import DENSE_MODEL_MESHES
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.tolerances import grad_tolerance_for

# The layouts of data parallelism. The runtime binds one pipeline stage, so the pipeline layouts add nothing.
MESHES = [pytest.param(DENSE_MODEL_MESHES[name], id=name) for name in ("ddp", "fsdp", "hsdp")]


def distribute_parameters(module: nn.Module, mesh: DeviceMesh, placements: tuple[Placement, ...]):
    """Turns the parameters of a module into ``DTensor`` objects without hooks. A tied parameter stays one."""
    distributed: dict[nn.Parameter, nn.Parameter] = {}
    for submodule in module.modules():
        for name, param in list(submodule.named_parameters(recurse=False, remove_duplicate=False)):
            if param not in distributed:
                data = distribute_tensor(param.data, mesh, placements)
                distributed[param] = nn.Parameter(data, requires_grad=param.requires_grad)
            submodule.register_parameter(name, distributed[param])


def place_hsdp(module: nn.Module, dist_ctx: DistributedContext):
    """Places the parameters of a module for HSDP on the dense mesh, as a ``ParameterRuntime`` expects them."""
    mesh = dist_ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE]
    dims = tuple(name for name in mesh.mesh_dim_names or () if mesh[name].size() > 1)
    if dims:
        placements = tuple(Shard(0) if name == DenseDim.DP_CP_SHARD else Replicate() for name in dims)
        distribute_parameters(module, mesh[dims], placements)


def make_runtime(training: bool = True, local_size_mib: int = 32) -> ParameterRuntime:
    """Builds a runtime that gathers along the data shard dimension of the dense mesh."""
    gradients = GradientBuckets(local_size_mib=local_size_mib) if training else None
    return ParameterRuntime(gather_dims={DenseDim.DP_CP_SHARD}, gradients=gradients)


@contextmanager
def entered(region: Region) -> Generator[None, None, None]:
    """Exits a region at the end of the block, with the error of the block if it raises."""
    try:
        yield
    except BaseException as error:
        region.exit(error)
        raise
    region.exit()


@contextmanager
def forward_pass(binding: ModuleBinding) -> Generator[ForwardPass, None, None]:
    """Runs a forward pass for the block and finishes it, with the error of the block if it raises."""
    forward = binding.start_forward()
    try:
        yield forward
    except BaseException as error:
        forward.finish(error)
        raise
    forward.finish()


def run_one_region(bound: BoundParameters, module: nn.Module, closure: Callable[[], None]):
    """Runs a module without other groups in one backward region and finishes the gradients of the step.

    An empty forward pass records the order. The closure runs the forward and the backward pass with the weights of the
    backward region.
    """
    binding = bound.module(module)
    with forward_pass(binding) as forward, entered(forward.enter(module)):
        pass
    with entered(binding.start_backward(BackwardKind.final).enter()):
        closure()
    bound.wait()


def assert_grads_match(model: nn.Module, reference: nn.Module, dtype: torch.dtype = torch.float32):
    """Compares the full gradients of a model with those of the same model on one device.

    A parameter that the reference did not use must have a zero gradient, because the runtime zeroes it instead of
    setting it to ``None``.
    """
    tolerance = grad_tolerance_for(dtype)
    for (name, param), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
        if not param.requires_grad:
            assert param.grad is None
            continue
        # The full gradient, because the shard of a rank can be empty.
        grad = param.grad.full_tensor() if isinstance(param.grad, DTensor) else param.grad
        if expected.grad is None:
            assert torch.equal(grad, torch.zeros_like(grad)), name
        else:
            assert_angle_and_norm_close(grad, expected.grad, tol=tolerance, name=name)


def local_part(param: nn.Parameter, full: torch.Tensor) -> torch.Tensor:
    """Returns the part of a full tensor that the rank holds for a parameter."""
    if isinstance(param, DTensor):
        return distribute_tensor(full, param.device_mesh, param.placements).to_local()
    return full


def local_grad(param: nn.Parameter) -> torch.Tensor:
    """Returns the local gradient of a parameter."""
    grad = param.grad
    assert grad is not None
    return grad.to_local() if isinstance(grad, DTensor) else grad
