import dataclasses
from collections.abc import Mapping, Sequence

from torch import nn

from .bucket import AnyBucketPlan, plan_buckets
from .parameter import GroupName, ParameterPlan, group_names, plan_parameters


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class ModulePlan:
    """The plan of one registered module: its groups, its parameters and its buckets.

    Attributes:
        name: The name of the module in errors: its class name and its place among the registered modules.
        roots: The root of each group by its name: the group of the module first, then the groups of its other roots.
        parameters: The parameters, in the order of ``plan_parameters()``.
        buckets: The buckets in reduction order. A parameter without a gather and without a gradient has none.
    """

    name: str
    roots: dict[GroupName, nn.Module]
    parameters: tuple[ParameterPlan, ...]
    buckets: tuple[AnyBucketPlan, ...]


def plan_modules(
    modules: Mapping[nn.Module, Sequence[nn.Module]],
    training: bool,
    bucket_size_mib: int,
    gather_dims: frozenset[str],
) -> dict[nn.Module, ModulePlan]:
    """Plans the parameters and buckets of every registered module.

    Args:
        modules: The roots of the other groups of each registered module, by module.
        training: Whether the job computes gradients.
        bucket_size_mib: The size limit of local buckets, in MiB.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The plan of each module.

    Raises:
        ValueError: If a parameter is shared by several modules, if a trainable parameter has no ``grad_dtype``, if
            the placements of a parameter are not supported, or if a shard does not match ``torch.chunk``.
    """
    plans: dict[nn.Module, ModulePlan] = {}
    # The first registered module of each parameter.
    first_module: dict[nn.Parameter, nn.Module] = {}

    for index, (module, group_roots) in enumerate(modules.items()):
        # Pipeline stages often share a class, so the class name alone is ambiguous.
        name = f"{type(module).__name__} #{index}"
        roots = group_names(module, group_roots)
        parameters = plan_parameters(module, roots, training)
        for parameter in parameters:
            owner = first_module.setdefault(parameter.sharded, module)
            if owner is not module:
                other = plans[owner]
                other_name = next(item.name for item in other.parameters if item.sharded is parameter.sharded)
                raise ValueError(
                    f"The parameter ({parameter.name}) of the module ({name}) is the parameter ({other_name}) of the "
                    f"module ({other.name}) too. Place tied parameters in one registered module."
                )
        buckets = plan_buckets(parameters, list(roots), bucket_size_mib, gather_dims)
        plans[module] = ModulePlan(name=name, roots=roots, parameters=parameters, buckets=buckets)

    return plans
