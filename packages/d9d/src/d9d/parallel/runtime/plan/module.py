import dataclasses
from collections.abc import Mapping, Sequence

from torch import nn

from .bucket import BucketPlan, plan_buckets
from .parameter import GroupName, ParameterName, ParameterPlan, group_names, plan_parameters


@dataclasses.dataclass(slots=True)
class ModulePlan:
    """The plan of one registered module: its groups, its buckets and its parameters without a bucket.

    Each parameter is in one bucket or in ``loose``.

    Attributes:
        roots: The root of each group by its name: the group of the module first, then the groups of its other roots.
        buckets: The buckets in reduction order.
        loose: The parameters without a bucket: those without a gather and without gradients.
    """

    roots: dict[GroupName, nn.Module]
    buckets: list[BucketPlan]
    loose: list[ParameterPlan]

    @property
    def parameters(self) -> list[ParameterPlan]:
        """The parameters of the module."""
        return [parameter for bucket in self.buckets for parameter in bucket.parameters] + self.loose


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
        bucket_size_mib: The size limit of buckets without a gather, in MiB.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The plan of each module.

    Raises:
        ValueError: If a parameter is shared by several modules, if a trainable parameter has no ``grad_dtype``, if
            the placements of a parameter are not supported, or if a shard does not match ``torch.chunk``.
    """
    plans: dict[nn.Module, ModulePlan] = {}
    # The first registered module of each parameter and the name of the parameter in it.
    owners: dict[int, tuple[nn.Module, ParameterName]] = {}

    for module, group_roots in modules.items():
        roots = group_names(module, group_roots)
        members = plan_parameters(module, roots, training)
        buckets, loose = plan_buckets(members, bucket_size_mib, gather_dims)
        plan = ModulePlan(roots=roots, buckets=buckets, loose=loose)
        for parameter in plan.parameters:
            owner, name = owners.setdefault(id(parameter.sharded), (module, parameter.name))
            if owner is not module:
                raise ValueError(
                    f"The parameter ({parameter.name}) of the module ({type(module).__name__}) is the parameter "
                    f"({name}) of the module ({type(owner).__name__}) too. Place tied parameters in one registered "
                    "module."
                )
        plans[module] = plan

    return plans
