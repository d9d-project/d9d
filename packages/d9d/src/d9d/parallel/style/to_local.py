import functools
from typing import Any

import torch
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, distribute_module, distribute_tensor
from torch.distributed.tensor.parallel import ParallelStyle


def _build_to_local_patched_class(
    module: nn.Module, grad_placement: tuple[Placement, ...], param_names: list[str]
) -> type:
    param_name_to_property = {
        param_name: property(lambda self, pn=param_name: self._parameters[pn].to_local(grad_placements=grad_placement))
        for param_name in param_names
    }
    return type(
        f"Replicate{module.__class__.__name__}",
        (module.__class__,),
        param_name_to_property,
    )


class _ModulePatch:
    def __init__(self, class_mapper: dict[str, type]):
        self._class_mapper = class_mapper

    def __call__(self, mod: nn.Module, *args: Any, **kwargs: Any):
        for submod_name, submod in mod.named_modules():
            submod.__class__ = self._class_mapper[submod_name]


class ToLocalParallel(ParallelStyle):
    """Parallel style that stores parameters as ``DTensor`` but computes with local tensors.

    Parameters become ``DTensor`` objects with the given placements. During the forward pass, the
    module sees them as local ``torch.Tensor`` objects. Use it for strategies such as Replicate, where
    the module code is not ``DTensor``-aware but gradient sync and checkpointing need ``DTensor``.
    """

    def __init__(self, param_placement: tuple[Placement, ...], grad_placement: tuple[Placement, ...]):
        """Constructs the ``ToLocalParallel`` object.

        Args:
            param_placement: The placements of the parameters, one per mesh dimension.
            grad_placement: The placements of the gradients, one per mesh dimension. They are passed to
                ``DTensor.to_local`` as ``grad_placements``.
        """
        self._grad_placement = grad_placement
        self._param_placement = param_placement

    def _distribute_tensors(
        self,
        parameters: dict[nn.Parameter, nn.Parameter],
        buffers: dict[torch.Tensor, torch.Tensor],
        name: str,
        module: nn.Module,
        device_mesh: DeviceMesh,
    ):
        # One distributed tensor per tensor, so that a tensor that several submodules hold stays tied.
        for param_name, param in module.named_parameters(recurse=False, remove_duplicate=False):
            if isinstance(param, DTensor):
                # A second call would wrap the DTensor again and add a second pair of class patches.
                raise ValueError(
                    f"The parameter ({f'{name}.{param_name}'.lstrip('.')}) is already a DTensor. Apply "
                    "ToLocalParallel once, to a module that contains all the modules to parallelize."
                )
            if param not in parameters:
                parameters[param] = nn.Parameter(
                    distribute_tensor(param.data, device_mesh, self._param_placement),
                    requires_grad=param.requires_grad,
                )
            module.register_parameter(param_name, parameters[param])
        # distribute_module() replicates the buffers that this function leaves, but one module at a time.
        for buffer_name, buffer in module.named_buffers(recurse=False, remove_duplicate=False):
            if buffer not in buffers:
                buffers[buffer] = distribute_tensor(buffer, device_mesh, [Replicate()] * device_mesh.ndim)
            # nn.Module.__setattr__() replaces a registered buffer and keeps its persistence.
            setattr(module, buffer_name, buffers[buffer])

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh):
        patched_classes = {}
        original_classes = {}

        for submod_name, submod in module.named_modules():
            param_names = [name for name, p in submod.named_parameters(recurse=False, remove_duplicate=False)]
            patched_classes[submod_name] = _build_to_local_patched_class(submod, self._grad_placement, param_names)
            original_classes[submod_name] = submod.__class__

        # One call for all submodules, which walks them itself, so that each tensor is distributed once.
        distribute_module(module, device_mesh, functools.partial(self._distribute_tensors, {}, {}))

        # Swap each submodule to a subclass whose parameter attributes return local tensors for the
        # forward pass. Restore the original classes afterwards, so parameter access returns DTensors again.
        module.register_forward_pre_hook(_ModulePatch(patched_classes))
        module.register_forward_hook(_ModulePatch(original_classes))
