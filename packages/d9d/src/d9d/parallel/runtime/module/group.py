import dataclasses

from torch import nn

from ..bucket import ParameterHandle, Reduction, WeightGather
from ..plan import GroupName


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


# Compared by identity: two groups with the same items are still two groups.
@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class BoundGroup:
    """One parameter group of a bound module.

    Attributes:
        name: The name of the group.
        root: The root module of the group.
        handles: The parameters of the group.
        gathers: The weight gathers that the group needs.
        reductions: The gradient reductions of the parameters of the group, in reduction order.
    """

    name: GroupName
    root: nn.Module
    handles: tuple[ParameterHandle, ...]
    gathers: tuple[WeightGather, ...]
    reductions: tuple[Reduction, ...]
