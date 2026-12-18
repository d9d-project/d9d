import dataclasses
from collections.abc import Sequence
from typing import TypeAlias

from torch import nn

ParameterName: TypeAlias = str
"""Type alias for the path of a parameter in its registered module, e.g. ``layers.3.attn.q_proj.weight``.

It identifies the parameter. A tied parameter has its first path, as in the state dict.
"""

GroupName: TypeAlias = str
"""Type alias for the path of the root of a parameter group in its registered module, e.g. ``layers.3``.

It identifies the group. The group of the registered module itself has the empty path.
"""


@dataclasses.dataclass(frozen=True, slots=True)
class ParameterOwner:
    """A module that holds a parameter, and the name of the parameter in it.

    Attributes:
        module: The module.
        name: The name of the parameter in ``module._parameters``.
    """

    module: nn.Module
    name: str


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class ParameterPlan:
    """The plan of one parameter: the parameter, the modules that hold it and the groups that hold it.

    Attributes:
        name: The path of the parameter in the registered module.
        owners: The modules that hold the parameter. A tied parameter has several.
        sharded: The parameter that the optimizer and checkpoints see: a ``DTensor``, or a plain tensor in a job
            without parallelism.
        trainable: Whether the job computes the gradient of the parameter, in ``sharded.grad_dtype``.
        groups: The groups that hold the parameter. A tied parameter or a shared module has several.
    """

    name: ParameterName
    owners: frozenset[ParameterOwner]
    sharded: nn.Parameter
    trainable: bool
    groups: frozenset[GroupName]


@dataclasses.dataclass(frozen=True, slots=True)
class _Visit:
    """A module that the walk of ``plan_parameters()`` still has to visit.

    Attributes:
        module: The module.
        prefix: The path of the module in the registered module, with a trailing dot, or empty for the module itself.
        group: The group of the parent of the module.
    """

    module: nn.Module
    prefix: str
    group: GroupName


@dataclasses.dataclass(slots=True)
class _ParameterDraft:
    """A parameter while the walk of ``plan_parameters()`` finds its owners and groups.

    Attributes:
        name: The path of the first visit.
        owners: The modules that hold the parameter so far.
        groups: The groups that hold the parameter so far.
    """

    name: ParameterName
    owners: set[ParameterOwner]
    groups: set[GroupName]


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


def plan_parameters(module: nn.Module, roots: dict[GroupName, nn.Module], training: bool) -> tuple[ParameterPlan, ...]:
    """Plans the parameters of a registered module and the groups that hold them.

    A group holds the parameters of its root and of the root's descendants, except those of other roots. A tied
    parameter has one plan.

    Args:
        module: The registered module.
        roots: The root of each group by its name, from ``group_names()``.
        training: Whether the job computes gradients.

    Returns:
        The parameters, in the order in which a walk of ``module`` reaches them for the last time.

    Raises:
        ValueError: If a trainable parameter has no ``grad_dtype``.
    """
    names = {root: name for name, root in roots.items()}
    drafts: dict[nn.Parameter, _ParameterDraft] = {}

    # One walk in preorder, as named_parameters() walks, so the first path of a tied parameter is its name in the
    # state dict. A module belongs to the group of the nearest root on its path, and a module that several paths
    # reach belongs to the group of each path. A loop instead of a nested recursive function, which would hold the
    # modules in a reference cycle.
    pending = [_Visit(module=module, prefix="", group="")]
    while pending:
        visit = pending.pop()
        group = names.get(visit.module, visit.group)
        for name, param in visit.module.named_parameters(recurse=False, remove_duplicate=False):
            draft = drafts.pop(param, None)
            if draft is None:
                draft = _ParameterDraft(name=visit.prefix + name, owners=set(), groups=set())
            # The last visit decides the place of a parameter, so a shared module comes with its last group.
            drafts[param] = draft
            draft.owners.add(ParameterOwner(module=visit.module, name=name))
            draft.groups.add(group)
        pending.extend(
            _Visit(module=child, prefix=f"{visit.prefix}{name}.", group=group)
            for name, child in reversed(list(visit.module.named_children()))
        )

    return tuple(
        ParameterPlan(
            name=draft.name,
            owners=frozenset(draft.owners),
            sharded=param,
            trainable=_is_trainable(draft.name, param, training),
            groups=frozenset(draft.groups),
        )
        for param, draft in drafts.items()
    )


def _is_trainable(name: ParameterName, param: nn.Parameter, training: bool) -> bool:
    trainable = training and param.requires_grad
    # PyTorch accepts a gradient of any dtype with grad_dtype None, but a gradient buffer needs one dtype.
    if trainable and param.grad_dtype is None:
        raise ValueError(
            f"The trainable parameter ({name}) has grad_dtype None, so the runtime cannot allocate its gradient "
            "buffer. Set grad_dtype to a dtype, e.g. param.grad_dtype = param.dtype."
        )
    return trainable
