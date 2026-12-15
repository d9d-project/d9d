import dataclasses
from collections.abc import Sequence
from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

ParameterName: TypeAlias = str
"""Type alias for the path of a parameter in its registered module, e.g. ``layers.3.attn.q_proj.weight``.

It identifies the parameter. A tied parameter has its first path, as in the state dict.
"""

GroupName: TypeAlias = str
"""Type alias for the path of the root of a parameter group in its registered module, e.g. ``layers.3``.

It identifies the group. The group of the registered module itself has the empty path.
"""


@dataclasses.dataclass(slots=True)
class ParameterPlan:
    """The plan of one parameter: the parameter, the modules that hold it and the groups that hold it.

    Attributes:
        name: The path of the parameter in the registered module.
        owners: Each module that holds the parameter, with its name there. A tied parameter has several.
        sharded: The parameter that the optimizer and checkpoints see: a ``DTensor``, or a plain tensor in a job
            without parallelism.
        grad_dtype: The dtype of the gradient, or ``None`` if the job computes no gradient of the parameter.
        groups: The groups that hold the parameter. A tied parameter or a shared module has several.
    """

    name: ParameterName
    owners: list[tuple[nn.Module, str]]
    sharded: nn.Parameter
    grad_dtype: torch.dtype | None
    groups: set[GroupName]


def module_path(root: nn.Module, module: nn.Module) -> str:
    """Returns the name of a module in errors: its path in a root module, or its class name outside of it.

    Args:
        root: The root module, e.g. a registered module.
        module: The module to name.

    Returns:
        The path of ``module`` in ``root``, e.g. ``layers.3``, or the class name for ``root`` itself and for a module
        outside it.
    """
    for path, submodule in root.named_modules(remove_duplicate=False):
        if submodule is module and path:
            return path
    return type(module).__name__


def local_tensor(data: Tensor) -> Tensor:
    """Returns the local tensor of a ``DTensor``, or the tensor itself.

    Args:
        data: A ``DTensor`` or a plain tensor.

    Returns:
        The tensor on this rank.
    """
    return data.to_local() if isinstance(data, DTensor) else data


def group_names(module: nn.Module, group_roots: Sequence[nn.Module]) -> dict[GroupName, nn.Module]:
    """Names the parameter groups of a registered module.

    Args:
        module: The registered module, the root of its own group.
        group_roots: The roots of the other groups.

    Returns:
        The root of each group by its name: the group of ``module`` first, then the groups of ``group_roots`` in their
        order.
    """
    paths: dict[nn.Module, GroupName] = {}
    for path, submodule in module.named_modules(remove_duplicate=False):
        paths.setdefault(submodule, path)
    return {paths[root]: root for root in [module, *group_roots]}


def plan_parameters(
    module: nn.Module, roots: dict[GroupName, nn.Module], training: bool
) -> dict[GroupName, list[ParameterPlan]]:
    """Plans the parameters of a registered module and the groups that hold them.

    A group holds the parameters of its root and of the root's descendants, except those of other roots. A tied
    parameter has one plan in every group that holds it.

    Args:
        module: The registered module.
        roots: The root of each group by its name, from ``group_names()``.
        training: Whether the job computes gradients.

    Returns:
        The parameters of each group by its name, in the order of a walk of ``module``.

    Raises:
        ValueError: If a trainable parameter has no ``grad_dtype``.
    """
    names = {root: name for name, root in roots.items()}
    members: dict[GroupName, dict[ParameterName, ParameterPlan]] = {name: {} for name in roots}
    known: dict[int, ParameterPlan] = {}

    # One walk in preorder, as named_parameters() walks, so the first path of a tied parameter is its name in the
    # state dict. A module belongs to the group of the nearest root on its path, and a module that several paths
    # reach belongs to the group of each path. A loop instead of a nested recursive function, which would hold the
    # modules in a reference cycle.
    pending: list[tuple[nn.Module, str, GroupName]] = [(module, "", "")]
    while pending:
        current, prefix, group = pending.pop()
        group = names.get(current, group)
        for name, param in current.named_parameters(recurse=False, remove_duplicate=False):
            plan = known.get(id(param))
            if plan is None:
                plan = _new_plan(prefix + name, param, training)
                known[id(param)] = plan
            if (current, name) not in plan.owners:
                plan.owners.append((current, name))
            plan.groups.add(group)
            members[group][plan.name] = plan
        pending.extend((child, f"{prefix}{name}.", group) for name, child in reversed(list(current.named_children())))

    return {name: list(group.values()) for name, group in members.items()}


def _new_plan(name: ParameterName, param: nn.Parameter, training: bool) -> ParameterPlan:
    trainable = training and param.requires_grad
    # PyTorch accepts a gradient of any dtype with grad_dtype None, but a gradient buffer needs one dtype.
    if trainable and param.grad_dtype is None:
        raise ValueError(
            f"The trainable parameter ({name}) has grad_dtype None, so the runtime cannot allocate its gradient "
            "buffer. Set grad_dtype to a dtype, e.g. param.grad_dtype = param.dtype."
        )
    return ParameterPlan(
        name=name, owners=[], sharded=param, grad_dtype=param.grad_dtype if trainable else None, groups=set()
    )
