import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from typing import TypeAlias, cast

import torch
from torch import Tensor, nn
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor, Shard

from d9d.parallel.placement import split_placement_dims

from .parameter import GroupName, ParameterName, ParameterPlan, local_tensor


@dataclasses.dataclass(frozen=True, slots=True)
class _Collectives:
    """The process groups of the collectives of a parameter.

    A mesh dimension that neither gathers nor sums the gradients shards the parameter for its layer, e.g. for expert
    parallelism. The runtime leaves it alone.

    Attributes:
        gather_group: The process group of the gather dimension, or ``None`` without a gather.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
    """

    gather_group: ProcessGroup | None
    replica_process_groups: tuple[ProcessGroup, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class _GatheredKey:
    """The properties that the parameters of one gathered bucket share."""

    collectives: _Collectives
    dtype: torch.dtype
    grad_dtype: torch.dtype | None
    groups: frozenset[GroupName]


@dataclasses.dataclass(frozen=True, slots=True)
class _LocalKey:
    """The properties that the parameters of one local bucket share."""

    collectives: _Collectives
    grad_dtype: torch.dtype


@dataclasses.dataclass(slots=True)
class GatheredBucketPlan:
    """The plan of a gathered bucket: parameters that the runtime gathers with one all-gather before their regions.

    Attributes:
        parameters: The parameters, in buffer order.
        gather_group: The process group of the gather dimension.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        dtype: The dtype of the weights.
        grad_dtype: The dtype of the gradients, or ``None`` in a frozen bucket.
    """

    parameters: list[ParameterPlan]
    gather_group: ProcessGroup
    replica_process_groups: tuple[ProcessGroup, ...]
    dtype: torch.dtype
    grad_dtype: torch.dtype | None

    @property
    def numel(self) -> int:
        """The number of elements of the buffers, including the padding of uneven chunks."""
        parts = self.gather_group.size()
        return sum(parts * chunk_width(parameter.sharded, parts) for parameter in self.parameters)

    @property
    def groups(self) -> frozenset[GroupName]:
        """The groups that hold the parameters of the bucket."""
        return frozenset(group for parameter in self.parameters for group in parameter.groups)


@dataclasses.dataclass(slots=True)
class LocalBucketPlan:
    """The plan of a local bucket: trainable parameters that regions compute with their local tensors, without a gather.

    Attributes:
        parameters: The parameters, in buffer order.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        grad_dtype: The dtype of the gradients.
    """

    parameters: list[ParameterPlan]
    replica_process_groups: tuple[ProcessGroup, ...]
    grad_dtype: torch.dtype

    @property
    def numel(self) -> int:
        """The number of elements of the gradient buffer."""
        return sum(local_tensor(parameter.sharded.data).numel() for parameter in self.parameters)

    @property
    def groups(self) -> frozenset[GroupName]:
        """The groups that hold the parameters of the bucket."""
        return frozenset(group for parameter in self.parameters for group in parameter.groups)


AnyBucketPlan: TypeAlias = GatheredBucketPlan | LocalBucketPlan
"""Type alias for the plan of a gathered or a local bucket."""


def chunk_places(plan: GatheredBucketPlan, flat: Tensor) -> dict[ParameterName, Tensor]:
    """Returns the place of each parameter in a flat buffer of a gathered bucket.

    Args:
        plan: The plan of the bucket.
        flat: A buffer with the padded chunks of all parameters.

    Returns:
        The place of each parameter: its padded chunks of all ranks, next to each other.
    """
    parts = plan.gather_group.size()
    places, offset = {}, 0
    for parameter in plan.parameters:
        width = chunk_width(parameter.sharded, parts)
        places[parameter.name] = flat[parts * offset : parts * (offset + width)]
        offset += width
    return places


def _collectives(parameter: ParameterPlan, gather_dims: frozenset[str]) -> _Collectives:
    data = parameter.sharded.data
    if not isinstance(data, DTensor):
        return _Collectives(gather_group=None, replica_process_groups=())

    dims = split_placement_dims(data)
    names = cast(tuple[str, ...], data.device_mesh.mesh_dim_names)
    gathered = [name for name in dims.shard_dim_names if name in gather_dims]

    if len(gathered) > 1 or any(data.placements[names.index(name)] != Shard(0) for name in gathered):
        raise ValueError(
            f"The placements ({data.placements}) of the parameter ({parameter.name}) shard it along the gather "
            f"dimensions ({gathered}) in a way the runtime cannot gather. Use Shard(0) along one gather dimension."
        )
    if gathered and len(dims.shard_dim_names) > 1:
        # The gather would rebuild the global row count, but the layer needs only its own part.
        raise ValueError(
            f"The placements ({data.placements}) of the parameter ({parameter.name}) shard it along a gather "
            "dimension and along another mesh dimension. Shard it along gather dimensions or other ones, not both."
        )

    replica_process_groups: tuple[ProcessGroup, ...] = ()
    if dims.replicate_dim_names:
        # From the innermost mesh dimension to the outermost, the order of the gradient synchronizer, so the sums
        # round the same way.
        replica_process_groups = tuple(data.device_mesh[dims.replicate_dim_names].get_all_groups()[::-1])
    return _Collectives(
        gather_group=data.device_mesh[gathered[0]].get_group() if gathered else None,
        replica_process_groups=replica_process_groups,
    )


def plan_buckets(
    members: Mapping[GroupName, Sequence[ParameterPlan]], bucket_size_mib: int, gather_dims: frozenset[str]
) -> tuple[list[AnyBucketPlan], list[ParameterPlan]]:
    """Puts the parameters of a module into buckets.

    Parameters share a gathered bucket when they share the groups that hold them, the process groups and the dtypes.
    Parameters share a local bucket when they share the process groups and the gradient dtype, up to
    ``bucket_size_mib``.

    Args:
        members: The parameters of each group by its name, in the order of the groups.
        bucket_size_mib: The size limit of local buckets, in MiB.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The buckets in reduction order, the buckets of the last group first, and the parameters without a bucket:
        those without a gather and without gradients.

    Raises:
        ValueError: If the placements of a parameter are not supported, or if the shard of a gathered parameter does
            not match ``torch.chunk``.
    """
    buckets: list[AnyBucketPlan] = []
    loose: list[ParameterPlan] = []
    gathered: dict[_GatheredKey, GatheredBucketPlan] = {}
    # The open local bucket of each key with the bytes of its gradients.
    local: dict[_LocalKey, tuple[LocalBucketPlan, int]] = {}
    max_bytes = bucket_size_mib * 1024 * 1024
    for parameter in _reduction_order(members):
        collectives = _collectives(parameter, gather_dims)
        gather_group, grad_dtype = collectives.gather_group, parameter.grad_dtype
        if gather_group is not None:
            # Gathered weights live only in their groups, so a bucket holds the parameters of the same groups,
            # whatever their size.
            gathered_key = _GatheredKey(
                collectives=collectives,
                dtype=parameter.sharded.dtype,
                grad_dtype=grad_dtype,
                groups=frozenset(parameter.groups),
            )
            gathered_bucket = gathered.get(gathered_key)
            if gathered_bucket is None:
                gathered_bucket = GatheredBucketPlan(
                    parameters=[],
                    gather_group=gather_group,
                    replica_process_groups=collectives.replica_process_groups,
                    dtype=parameter.sharded.dtype,
                    grad_dtype=grad_dtype,
                )
                gathered[gathered_key] = gathered_bucket
                buckets.append(gathered_bucket)
            _check_shard(gather_group, parameter)
            gathered_bucket.parameters.append(parameter)
        elif grad_dtype is not None:
            local_key = _LocalKey(collectives=collectives, grad_dtype=grad_dtype)
            nbytes = local_tensor(parameter.sharded.data).numel() * grad_dtype.itemsize
            local_bucket, filled = local.get(local_key, (None, 0))
            if local_bucket is None or filled + nbytes > max_bytes:
                local_bucket = LocalBucketPlan(
                    parameters=[], replica_process_groups=collectives.replica_process_groups, grad_dtype=grad_dtype
                )
                filled = 0
                buckets.append(local_bucket)
            local_bucket.parameters.append(parameter)
            local[local_key] = (local_bucket, filled + nbytes)
        else:
            # Without a gather or gradients, the runtime has nothing to do for a parameter.
            loose.append(parameter)
    return buckets, loose


def _reduction_order(members: Mapping[GroupName, Sequence[ParameterPlan]]) -> Iterator[ParameterPlan]:
    last: dict[ParameterName, GroupName] = {}
    for group, parameters in members.items():
        for parameter in parameters:
            last[parameter.name] = group
    # The groups in reverse, as a backward pass usually reaches the groups that the forward pass runs last. A tied
    # parameter comes once, with the last group that holds it.
    for group, parameters in reversed(list(members.items())):
        for parameter in reversed(parameters):
            if last[parameter.name] == group:
                yield parameter


def _check_shard(gather_group: ProcessGroup, parameter: ParameterPlan):
    # The layout of the buffers follows torch.chunk, so another split would put the shards at wrong places.
    expected = shard_sizes(parameter.sharded, gather_group.size())[gather_group.rank()]
    local = local_tensor(parameter.sharded.data).numel()
    if local != expected:
        raise ValueError(
            f"The shard of the parameter ({parameter.name}) has ({local}) elements, but torch.chunk gives "
            f"({expected}). Distribute the parameter with distribute_tensor(), whose Shard(0) chunks follow "
            "torch.chunk."
        )


def chunk_width(sharded: nn.Parameter, parts: int) -> int:
    """Returns the number of elements of the padded chunk of each rank of a ``Shard(0)`` parameter.

    Every rank holds a padded chunk of this size, so the collectives need no uneven variants.

    Args:
        sharded: The sharded parameter.
        parts: The number of ranks of the gather dimension.

    Returns:
        The number of elements of the chunk.
    """
    return shard_sizes(sharded, parts)[0]


def shard_sizes(sharded: nn.Parameter, parts: int) -> list[int]:
    """Returns the number of elements of the ``Shard(0)`` shard of each rank, without padding.

    Args:
        sharded: The sharded parameter.
        parts: The number of ranks of the gather dimension.

    Returns:
        The number of elements of each shard, by rank.
    """
    # A DTensor with Shard(0) follows torch.chunk, which returns fewer chunks than parts when the rows run out.
    sizes = [chunk.numel() for chunk in torch.chunk(torch.empty(sharded.shape, device="meta"), parts)]
    return sizes + [0] * (parts - len(sizes))
