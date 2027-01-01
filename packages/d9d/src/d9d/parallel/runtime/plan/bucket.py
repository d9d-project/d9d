import dataclasses
import math
from collections.abc import Sequence
from typing import TypeAlias

import torch
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor, Shard

from d9d.parallel.placement import (
    DimCollective,
    RegionPlacements,
    dim_collectives,
    local_tensor,
    marked_region_placements,
    stored_placements,
)

from .parameter import GroupName, ParameterPlan


@dataclasses.dataclass(frozen=True, slots=True)
class GradientBuckets:
    """How the runtime keeps the gradients of a training job.

    Attributes:
        local_size_mib: The size limit of a local bucket, in MiB.
    """

    local_size_mib: int


@dataclasses.dataclass(frozen=True, slots=True)
class _Collectives:
    """The process groups of the collectives of a parameter.

    A ``Shard`` that the module computes with, e.g. of the experts, needs no collective.

    Attributes:
        gather_group: The process group of the gathered dimension, or ``None`` without a gather.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
    """

    gather_group: ProcessGroup | None
    replica_process_groups: tuple[ProcessGroup, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class _GatheredKey:
    """The properties that the parameters of one gathered bucket share."""

    gather_group: ProcessGroup
    replica_process_groups: tuple[ProcessGroup, ...]
    dtype: torch.dtype
    grad_dtype: torch.dtype | None
    groups: frozenset[GroupName]


@dataclasses.dataclass(frozen=True, slots=True)
class _LocalKey:
    """The properties that the parameters of one local bucket share."""

    replica_process_groups: tuple[ProcessGroup, ...]
    grad_dtype: torch.dtype


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class BucketSlot:
    """One parameter in the flat buffers of a bucket.

    Attributes:
        parameter: The parameter.
        offset: The first element of the parameter in the flat buffer of this rank: the gradient shard of a gathered
            bucket, or the gradients of a local bucket.
        width: The number of elements of the parameter in that buffer. In a gathered bucket, it is the padded chunk
            that every rank holds, so the collectives need no uneven variants.
        shape: The shape of the tensor that the regions compute with: the gathered tensor of a gathered bucket, or the
            local tensor of a local bucket.
    """

    parameter: ParameterPlan
    offset: int
    width: int
    shape: torch.Size


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class GatheredBucketPlan:
    """The plan of a gathered bucket: parameters that the runtime gathers with one all-gather before their regions.

    Attributes:
        slots: The parameters, in buffer order.
        groups: The groups that hold the parameters.
        gather_group: The process group of the gathered dimension.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        dtype: The dtype of the weights.
        grad_dtype: The dtype of the gradients, or ``None`` in a frozen bucket.
    """

    slots: tuple[BucketSlot, ...]
    groups: frozenset[GroupName]
    gather_group: ProcessGroup
    replica_process_groups: tuple[ProcessGroup, ...]
    dtype: torch.dtype
    grad_dtype: torch.dtype | None

    @property
    def shard_numel(self) -> int:
        """The number of elements of the shard of each rank, including the padding of uneven chunks."""
        return sum(slot.width for slot in self.slots)

    @property
    def numel(self) -> int:
        """The number of elements of the unsharded buffers, including the padding of uneven chunks."""
        return self.gather_group.size() * self.shard_numel


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class LocalBucketPlan:
    """The plan of a local bucket: trainable parameters that regions compute with their local tensors, without a gather.

    Attributes:
        slots: The parameters, in buffer order.
        groups: The groups that hold the parameters.
        replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        grad_dtype: The dtype of the gradients.
    """

    slots: tuple[BucketSlot, ...]
    groups: frozenset[GroupName]
    replica_process_groups: tuple[ProcessGroup, ...]
    grad_dtype: torch.dtype

    @property
    def numel(self) -> int:
        """The number of elements of the gradient buffer."""
        return sum(slot.width for slot in self.slots)


AnyBucketPlan: TypeAlias = GatheredBucketPlan | LocalBucketPlan
"""Type alias for the plan of a gathered or a local bucket."""


def chunk_places(plan: GatheredBucketPlan, flat: Tensor) -> list[Tensor]:
    """Returns the place of each parameter in an unsharded buffer of a gathered bucket.

    Args:
        plan: The plan of the bucket.
        flat: A buffer of ``plan.numel`` elements.

    Returns:
        The place of each slot: the padded chunks of all ranks of the parameter, next to each other.
    """
    parts = plan.gather_group.size()
    return [flat[parts * slot.offset : parts * (slot.offset + slot.width)] for slot in plan.slots]


def shard_places(plan: GatheredBucketPlan, shard: Tensor) -> list[Tensor]:
    """Returns the local tensor of each parameter in the flat shard of this rank of a gathered bucket.

    Args:
        plan: The plan of the bucket.
        shard: A buffer of ``plan.shard_numel`` elements.

    Returns:
        The local tensor of each slot: a view of ``shard`` without the padding, in the shape of the local shard.
    """
    places = []
    for slot in plan.slots:
        local = local_tensor(slot.parameter.sharded.data)
        places.append(shard[slot.offset : slot.offset + local.numel()].view(local.shape))
    return places


def local_places(plan: LocalBucketPlan, flat: Tensor) -> list[Tensor]:
    """Returns the local tensor of each parameter in the flat gradients of a local bucket.

    Args:
        plan: The plan of the bucket.
        flat: A buffer of ``plan.numel`` elements.

    Returns:
        The local tensor of each slot: a view of ``flat`` in the shape of the local data.
    """
    return [flat[slot.offset : slot.offset + slot.width].view(slot.shape) for slot in plan.slots]


def _region_placements(parameter: ParameterPlan) -> RegionPlacements | None:
    # distribute_parameters() marks every module that holds the parameter. The order of the owners differs between
    # ranks, so the marks must agree.
    marks = {
        region
        for owner in parameter.owners
        if (region := marked_region_placements(owner.module, owner.name)) is not None
    }
    if len(marks) > 1:
        raise ValueError(
            f"The modules that hold the parameter ({parameter.name}) mark different region placements "
            f"({', '.join(sorted(map(str, marks)))}). Tie the parameters before you place them."
        )
    return next(iter(marks), None)


def _collectives(parameter: ParameterPlan, region: RegionPlacements | None) -> _Collectives:
    data = parameter.sharded.data
    if not isinstance(data, DTensor):
        if region is not None:
            # The mark is stale, e.g. a module replaced its placed parameter, so a trainable replacement would keep
            # unreduced gradients.
            raise ValueError(
                f"The parameter ({parameter.name}) is not a DTensor, but its module marks region placements for "
                "it. Place the new parameter with distribute_parameters()."
            )
        return _Collectives(gather_group=None, replica_process_groups=())

    if data.device_mesh.mesh_dim_names is None:
        raise ValueError(
            f"The device mesh of the parameter ({parameter.name}) has no dimension names. Build the mesh with "
            "mesh_dim_names."
        )
    if region is None:
        raise ValueError(
            f"The parameter ({parameter.name}) has no region placements. Place it with distribute_parameters() or "
            "a parallelize_*() function."
        )
    # Code can assign another DTensor to a placed name, which keeps the mark of the placed parameter, so check again.
    subject = f"the parameter ({parameter.name})"
    collectives = dim_collectives(subject, data.placements, region)
    expected = stored_placements(subject, data.placements, collectives, data.device_mesh, data.shape)
    if tuple(data.placements) != expected:
        raise ValueError(
            f"The placements ({list(data.placements)}) of {subject} do not nest its shards as its region "
            f"placements need ({list(expected)}). Place it with distribute_parameters()."
        )
    names = [str(name) for name in data.device_mesh.mesh_dim_names]
    gathered = [name for name, collective in zip(names, collectives, strict=True) if collective == DimCollective.GATHER]
    summed = [name for name, collective in zip(names, collectives, strict=True) if collective == DimCollective.SUM]

    replica_process_groups: tuple[ProcessGroup, ...] = ()
    if summed:
        # Every rank sums along the dimensions in the same order, so that all ranks round the sums the same way.
        replica_process_groups = tuple(data.device_mesh[tuple(summed)].get_all_groups()[::-1])
    return _Collectives(
        gather_group=data.device_mesh[gathered[0]].get_group() if gathered else None,
        replica_process_groups=replica_process_groups,
    )


def _region_shape(parameter: ParameterPlan, region: RegionPlacements | None) -> torch.Size:
    # The local tensor of the compute placements, which DTensor splits with torch.chunk in mesh order.
    data = parameter.sharded.data
    if not isinstance(data, DTensor) or region is None:
        return data.shape
    coordinate = data.device_mesh.get_coordinate()
    if coordinate is None:
        raise ValueError(
            f"The parameter ({parameter.name}) is on a device mesh without this rank. Place it on a mesh that "
            "contains every rank that registers it."
        )
    shape = list(data.shape)
    for mesh_dim, placement in enumerate(region.compute_placements):
        if isinstance(placement, Shard):
            sizes = _chunk_sizes(shape[placement.dim], data.device_mesh.size(mesh_dim))
            shape[placement.dim] = sizes[coordinate[mesh_dim]]
    return torch.Size(shape)


@dataclasses.dataclass(slots=True)
class _BucketDraft:
    """The parameters of a bucket while ``plan_buckets()`` fills it.

    Attributes:
        key: The properties that the parameters share.
        slots: The parameters, in buffer order.
        nbytes: The size of the gradients of a local bucket, which closes at the size limit.
    """

    key: _GatheredKey | _LocalKey
    slots: list[BucketSlot] = dataclasses.field(default_factory=list)
    nbytes: int = 0

    def add(self, parameter: ParameterPlan, shape: torch.Size, width: int):
        """Puts a parameter after the others in the buffers.

        Args:
            parameter: The parameter.
            shape: The shape of the tensor that the regions compute with.
            width: The number of elements of the parameter in the flat buffer of this rank.
        """
        offset = self.slots[-1].offset + self.slots[-1].width if self.slots else 0
        self.slots.append(BucketSlot(parameter=parameter, offset=offset, width=width, shape=shape))


def plan_buckets(
    parameters: Sequence[ParameterPlan],
    groups: Sequence[GroupName],
    gradients: GradientBuckets | None,
) -> tuple[AnyBucketPlan, ...]:
    """Puts the parameters of a module into buckets.

    Parameters share a gathered bucket when they share the groups that hold them, the process groups and the dtypes.
    Parameters share a local bucket when they share the process groups and the gradient dtype, up to
    ``gradients.local_size_mib``. A parameter without a gather and without a gradient gets no bucket.

    Args:
        parameters: The parameters, in the order of ``plan_parameters()``.
        groups: The names of the groups, in the order of their roots.
        gradients: How to keep the gradients, or ``None`` for a job without gradients.

    Returns:
        The buckets in reduction order, the buckets of the last group first.

    Raises:
        ValueError: If a ``DTensor`` parameter has no region placements, if the runtime does not support the
            placements of a parameter, or if the shard of a gathered parameter does not match ``torch.chunk``.
    """
    drafts: list[_BucketDraft] = []
    gathered: dict[_GatheredKey, _BucketDraft] = {}
    # The open local bucket of each key.
    local: dict[_LocalKey, _BucketDraft] = {}
    # Without gradients, no parameter is trainable, so none gets a local bucket.
    max_bytes = 0 if gradients is None else gradients.local_size_mib * 1024 * 1024
    for parameter in _reduction_order(parameters, groups):
        region = _region_placements(parameter)
        collectives = _collectives(parameter, region)
        shape = _region_shape(parameter, region)
        grad_dtype = parameter.sharded.grad_dtype if parameter.trainable else None
        if collectives.gather_group is not None:
            _check_shard(collectives.gather_group, parameter, shape)
            # Gathered weights live only in their groups, so a bucket holds the parameters of the same groups,
            # whatever their size.
            gathered_key = _GatheredKey(
                gather_group=collectives.gather_group,
                replica_process_groups=collectives.replica_process_groups,
                dtype=parameter.sharded.dtype,
                grad_dtype=grad_dtype,
                groups=parameter.groups,
            )
            draft = gathered.get(gathered_key)
            if draft is None:
                draft = _BucketDraft(key=gathered_key)
                gathered[gathered_key] = draft
                drafts.append(draft)
            draft.add(parameter, shape, _chunk_width(shape, collectives.gather_group.size()))
        elif grad_dtype is not None:
            local_key = _LocalKey(replica_process_groups=collectives.replica_process_groups, grad_dtype=grad_dtype)
            nbytes = shape.numel() * grad_dtype.itemsize
            draft = local.get(local_key)
            if draft is None or draft.nbytes + nbytes > max_bytes:
                draft = _BucketDraft(key=local_key)
                local[local_key] = draft
                drafts.append(draft)
            draft.add(parameter, shape, shape.numel())
            draft.nbytes += nbytes
    return tuple(_build_bucket(draft) for draft in drafts)


def _build_bucket(draft: _BucketDraft) -> AnyBucketPlan:
    match draft.key:
        case _GatheredKey() as key:
            return GatheredBucketPlan(
                slots=tuple(draft.slots),
                groups=key.groups,
                gather_group=key.gather_group,
                replica_process_groups=key.replica_process_groups,
                dtype=key.dtype,
                grad_dtype=key.grad_dtype,
            )
        case _LocalKey() as key:
            return LocalBucketPlan(
                slots=tuple(draft.slots),
                groups=frozenset(group for slot in draft.slots for group in slot.parameter.groups),
                replica_process_groups=key.replica_process_groups,
                grad_dtype=key.grad_dtype,
            )
        case _:
            raise ValueError(f"Unknown bucket key ({type(draft.key).__name__}).")


def _reduction_order(parameters: Sequence[ParameterPlan], groups: Sequence[GroupName]) -> list[ParameterPlan]:
    group_position = {group: index for index, group in enumerate(groups)}
    walk_position = {parameter: index for index, parameter in enumerate(parameters)}
    # The groups in reverse, as a backward pass usually reaches the groups that the forward pass runs last. A tied
    # parameter comes with the last group that holds it. Within a group, the parameters come in reverse.
    return sorted(
        parameters,
        key=lambda parameter: (max(group_position[group] for group in parameter.groups), walk_position[parameter]),
        reverse=True,
    )


def _check_shard(gather_group: ProcessGroup, parameter: ParameterPlan, shape: torch.Size):
    # The layout of the buffers follows torch.chunk, so another split would put the shards at wrong places.
    expected = _chunk_numels(shape, gather_group.size())[gather_group.rank()]
    local = local_tensor(parameter.sharded.data).numel()
    if local != expected:
        raise ValueError(
            f"The shard of the parameter ({parameter.name}) has {local} elements, but torch.chunk gives "
            f"{expected}. Place the parameter with distribute_parameters(), whose shards follow torch.chunk."
        )


def _chunk_width(shape: torch.Size, parts: int) -> int:
    """Returns the number of elements of the padded chunk of each rank of a gathered tensor.

    Every rank holds a padded chunk of this size, so the collectives need no uneven variants.

    Args:
        shape: The shape of the gathered tensor.
        parts: The number of ranks of the gathered dimension.

    Returns:
        The number of elements of the chunk.
    """
    return _chunk_numels(shape, parts)[0]


def _chunk_numels(shape: torch.Size, parts: int) -> list[int]:
    """Returns the number of elements of the ``torch.chunk`` chunk of dimension 0 of each rank, without padding.

    Args:
        shape: The shape of the gathered tensor.
        parts: The number of ranks of the gathered dimension.

    Returns:
        The number of elements of each chunk, by rank.
    """
    row = math.prod(shape[1:])
    return [rows * row for rows in _chunk_sizes(shape[0], parts)]


def _chunk_sizes(size: int, parts: int) -> list[int]:
    # torch.chunk returns fewer chunks than parts when the elements run out, so the last ranks get none.
    sizes = [len(chunk) for chunk in torch.chunk(torch.empty(size, device="meta"), parts)]
    return sizes + [0] * (parts - len(sizes))
