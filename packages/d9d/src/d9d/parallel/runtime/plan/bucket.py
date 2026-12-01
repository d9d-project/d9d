import dataclasses
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import cast

import torch
from torch import Tensor, nn
from torch.distributed import DeviceMesh, ProcessGroup
from torch.distributed.tensor import DTensor, Shard

from d9d.parallel.placement import split_placement_dims

from .parameter import GroupName, ParameterName, ParameterPlan, local_tensor


@dataclasses.dataclass(frozen=True, slots=True)
class DimRoles:
    """The roles of the mesh dimensions of a parameter.

    A dimension that is neither the gather dimension nor a replica dimension shards the parameter for its layer, e.g.
    for expert parallelism. The runtime leaves it alone.

    Attributes:
        gather: The dimension that the runtime gathers before compute, or ``None``.
        replicas: The dimensions over which the runtime sums the gradients.
    """

    gather: str | None
    replicas: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class BucketKey:
    """The properties that the parameters of one bucket share.

    Attributes:
        mesh: The device mesh of the parameters, or ``None`` for plain tensors.
        roles: The roles of the mesh dimensions.
        dtype: The dtype of the weights.
        grad_dtype: The dtype of the gradients, or ``None`` in a frozen bucket.
        groups: The groups that hold the gathered parameters, or empty without a gather.
        trainable: Whether the parameters are trainable.
    """

    mesh: DeviceMesh | None
    roles: DimRoles
    dtype: torch.dtype
    grad_dtype: torch.dtype | None
    groups: frozenset[GroupName]
    trainable: bool


@dataclasses.dataclass(slots=True)
class BucketPlan:
    """The plan of one bucket: parameters that share their collectives and buffers.

    Attributes:
        parameters: The parameters, in buffer order.
        gather_group: The process group of the gather dimension, or ``None`` without a gather.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        dtype: The dtype of the weights.
        grad_dtype: The dtype of the gradients, or ``None`` in a frozen bucket.
        trainable: Whether the parameters are trainable.
    """

    parameters: list[ParameterPlan]
    gather_group: ProcessGroup | None
    replica_process_groups: list[ProcessGroup]
    dtype: torch.dtype
    grad_dtype: torch.dtype | None
    trainable: bool

    @property
    def numel(self) -> int:
        """The number of elements of the buffers, including the padding of uneven chunks."""
        if self.gather_group is None:
            return sum(local_tensor(parameter.sharded.data).numel() for parameter in self.parameters)
        parts = self.gather_group.size()
        return sum(parts * chunk_width(parameter.sharded, parts) for parameter in self.parameters)

    @property
    def groups(self) -> frozenset[GroupName]:
        """The groups that hold the parameters of the bucket."""
        return frozenset(group for parameter in self.parameters for group in parameter.groups)


def chunk_places(
    gather_group: ProcessGroup, parameters: Sequence[ParameterPlan], flat: Tensor
) -> dict[ParameterName, Tensor]:
    """Returns the place of each parameter in a flat buffer of a gathered bucket.

    Args:
        gather_group: The process group of the gather dimension.
        parameters: The parameters of the bucket, in buffer order.
        flat: A buffer with the padded chunks of all parameters.

    Returns:
        The place of each parameter: its padded chunks of all ranks, next to each other.
    """
    parts = gather_group.size()
    places, offset = {}, 0
    for parameter in parameters:
        width = chunk_width(parameter.sharded, parts)
        places[parameter.name] = flat[parts * offset : parts * (offset + width)]
        offset += width
    return places


def classify_dims(parameter: ParameterPlan, data: DTensor, gather_dims: frozenset[str]) -> DimRoles:
    """Assigns a role to each mesh dimension of a parameter.

    Args:
        parameter: The parameter, whose name the errors report.
        data: The data of the sharded parameter.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The roles of the mesh dimensions.

    Raises:
        ValueError: If the parameter is sharded along several gather dimensions, not with ``Shard(0)``, or along a
            gather dimension and another one.
    """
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

    return DimRoles(gather=gathered[0] if gathered else None, replicas=dims.replicate_dim_names)


def _bucket_key(parameter: ParameterPlan, gather_dims: frozenset[str]) -> BucketKey:
    data = parameter.sharded.data
    mesh, roles = None, DimRoles(gather=None, replicas=())
    if isinstance(data, DTensor):
        mesh, roles = data.device_mesh, classify_dims(parameter, data, gather_dims)
    return BucketKey(
        mesh=mesh,
        roles=roles,
        dtype=parameter.sharded.dtype,
        # The gradient dtype of a frozen parameter does not matter, so frozen parameters share buckets regardless.
        grad_dtype=parameter.sharded.grad_dtype if parameter.trainable else None,
        # Gathered weights live only in their groups. Weights without a gather live all the time.
        groups=frozenset() if roles.gather is None else frozenset(parameter.groups),
        trainable=parameter.trainable,
    )


def _new_bucket(key: BucketKey) -> BucketPlan:
    gather_group, replica_process_groups = None, []
    if key.mesh is not None:
        if key.roles.gather is not None:
            gather_group = key.mesh[key.roles.gather].get_group()
        if key.roles.replicas:
            # From the innermost mesh dimension to the outermost, the order of the gradient synchronizer, so the sums
            # round the same way.
            replica_process_groups = key.mesh[key.roles.replicas].get_all_groups()[::-1]

    return BucketPlan(
        parameters=[],
        gather_group=gather_group,
        replica_process_groups=replica_process_groups,
        dtype=key.dtype,
        grad_dtype=key.grad_dtype,
        trainable=key.trainable,
    )


def plan_buckets(
    members: Mapping[GroupName, Sequence[ParameterPlan]], bucket_size_mib: int, gather_dims: frozenset[str]
) -> tuple[list[BucketPlan], list[ParameterPlan]]:
    """Puts the parameters of a module into buckets.

    Args:
        members: The parameters of each group by its name, in the order of the groups.
        bucket_size_mib: The size limit of buckets without a gather, in MiB.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The buckets in reduction order, the buckets of the last group first, and the parameters without a bucket:
        those without a gather and without gradients.

    Raises:
        ValueError: If the placements of a parameter are not supported, or if the shard of a gathered parameter does
            not match ``torch.chunk``.
    """
    buckets: list[BucketPlan] = []
    loose: list[ParameterPlan] = []
    open_buckets: dict[BucketKey, BucketPlan] = {}
    max_bytes = bucket_size_mib * 1024 * 1024
    for parameter in _reduction_order(members):
        key = _bucket_key(parameter, gather_dims)
        # Without a gather or gradients, the runtime has nothing to do for a parameter.
        if key.roles.gather is None and not parameter.trainable:
            loose.append(parameter)
            continue
        bucket = open_buckets.get(key)
        if bucket is None or _overflows(bucket, parameter, max_bytes):
            bucket = _new_bucket(key)
            open_buckets[key] = bucket
            buckets.append(bucket)
        _add_parameter(bucket, parameter)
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


def _overflows(bucket: BucketPlan, parameter: ParameterPlan, max_bytes: int) -> bool:
    # A gathered bucket holds the parameters of its groups, whatever their size.
    if bucket.gather_group is not None:
        return False
    # A bucket without a gather is trainable, and plan_groups() rejects a trainable parameter without grad_dtype.
    itemsize = cast(torch.dtype, bucket.grad_dtype).itemsize
    return (bucket.numel + local_tensor(parameter.sharded.data).numel()) * itemsize > max_bytes


def _add_parameter(bucket: BucketPlan, parameter: ParameterPlan):
    if bucket.gather_group is not None:
        _check_shard(bucket.gather_group, parameter)
    bucket.parameters.append(parameter)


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
    # Matches a DTensor with Shard(0), which follows torch.chunk: full chunks first, so the last ones are smaller.
    rows, row_size = sharded.shape[0], math.prod(sharded.shape[1:])
    full = math.ceil(rows / parts)
    return [max(0, min(full, rows - full * rank)) * row_size for rank in range(parts)]
