import dataclasses
from collections.abc import Sequence
from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor, Shard

from d9d.parallel.placement import local_tensor, split_placement_dims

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
    """

    parameter: ParameterPlan
    offset: int
    width: int


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class GatheredBucketPlan:
    """The plan of a gathered bucket: parameters that the runtime gathers with one all-gather before their regions.

    Attributes:
        slots: The parameters, in buffer order.
        groups: The groups that hold the parameters.
        gather_group: The process group of the gather dimension.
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
    return [
        flat[slot.offset : slot.offset + slot.width].view(local_tensor(slot.parameter.sharded.data).shape)
        for slot in plan.slots
    ]


def _collectives(parameter: ParameterPlan, gather_dims: frozenset[str]) -> _Collectives:
    data = parameter.sharded.data
    if not isinstance(data, DTensor):
        return _Collectives(gather_group=None, replica_process_groups=())

    # It raises if the mesh has no dimension names.
    dims = split_placement_dims(data)
    placements = dict(zip(data.device_mesh.mesh_dim_names or (), data.placements, strict=True))
    gathered = [name for name in dims.shard_dim_names if name in gather_dims]

    if len(gathered) > 1 or any(placements[name] != Shard(0) for name in gathered):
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


@dataclasses.dataclass(slots=True)
class _BucketDraft:
    """The parameters of a bucket while ``plan_buckets()`` fills it.

    Attributes:
        key: The properties that the parameters share.
        parameters: The parameters, in buffer order.
        nbytes: The size of the gradients of a local bucket, which closes at the size limit.
    """

    key: _GatheredKey | _LocalKey
    parameters: list[ParameterPlan]
    nbytes: int = 0


def plan_buckets(
    parameters: Sequence[ParameterPlan],
    groups: Sequence[GroupName],
    gradients: GradientBuckets | None,
    gather_dims: frozenset[str],
) -> tuple[AnyBucketPlan, ...]:
    """Puts the parameters of a module into buckets.

    Parameters share a gathered bucket when they share the groups that hold them, the process groups and the dtypes.
    Parameters share a local bucket when they share the process groups and the gradient dtype, up to
    ``gradients.local_size_mib``. A parameter without a gather and without a gradient gets no bucket.

    Args:
        parameters: The parameters, in the order of ``plan_parameters()``.
        groups: The names of the groups, in the order of their roots.
        gradients: How to keep the gradients, or ``None`` for a job without gradients.
        gather_dims: The mesh dimensions along which data parallelism shards parameters.

    Returns:
        The buckets in reduction order, the buckets of the last group first.

    Raises:
        ValueError: If the placements of a parameter are not supported, or if the shard of a gathered parameter does
            not match ``torch.chunk``.
    """
    drafts: list[_BucketDraft] = []
    gathered: dict[_GatheredKey, _BucketDraft] = {}
    # The open local bucket of each key.
    local: dict[_LocalKey, _BucketDraft] = {}
    # Without gradients, no parameter is trainable, so none gets a local bucket.
    max_bytes = 0 if gradients is None else gradients.local_size_mib * 1024 * 1024
    for parameter in _reduction_order(parameters, groups):
        collectives = _collectives(parameter, gather_dims)
        grad_dtype = parameter.sharded.grad_dtype if parameter.trainable else None
        if collectives.gather_group is not None:
            _check_shard(collectives.gather_group, parameter)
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
                draft = _BucketDraft(key=gathered_key, parameters=[])
                gathered[gathered_key] = draft
                drafts.append(draft)
            draft.parameters.append(parameter)
        elif grad_dtype is not None:
            local_key = _LocalKey(replica_process_groups=collectives.replica_process_groups, grad_dtype=grad_dtype)
            nbytes = local_tensor(parameter.sharded.data).numel() * grad_dtype.itemsize
            draft = local.get(local_key)
            if draft is None or draft.nbytes + nbytes > max_bytes:
                draft = _BucketDraft(key=local_key, parameters=[])
                local[local_key] = draft
                drafts.append(draft)
            draft.parameters.append(parameter)
            draft.nbytes += nbytes
    return tuple(_build_bucket(draft) for draft in drafts)


def _build_bucket(draft: _BucketDraft) -> AnyBucketPlan:
    match draft.key:
        case _GatheredKey() as key:
            parts = key.gather_group.size()
            return GatheredBucketPlan(
                slots=_slots(
                    draft.parameters, [_chunk_width(parameter.sharded, parts) for parameter in draft.parameters]
                ),
                groups=key.groups,
                gather_group=key.gather_group,
                replica_process_groups=key.replica_process_groups,
                dtype=key.dtype,
                grad_dtype=key.grad_dtype,
            )
        case _LocalKey() as key:
            return LocalBucketPlan(
                slots=_slots(
                    draft.parameters,
                    [local_tensor(parameter.sharded.data).numel() for parameter in draft.parameters],
                ),
                groups=frozenset(group for parameter in draft.parameters for group in parameter.groups),
                replica_process_groups=key.replica_process_groups,
                grad_dtype=key.grad_dtype,
            )
        case _:
            raise ValueError(f"Unknown bucket key ({type(draft.key).__name__}).")


def _slots(parameters: Sequence[ParameterPlan], widths: Sequence[int]) -> tuple[BucketSlot, ...]:
    slots, offset = [], 0
    for parameter, width in zip(parameters, widths, strict=True):
        slots.append(BucketSlot(parameter=parameter, offset=offset, width=width))
        offset += width
    return tuple(slots)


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


def _check_shard(gather_group: ProcessGroup, parameter: ParameterPlan):
    # The layout of the buffers follows torch.chunk, so another split would put the shards at wrong places.
    expected = _shard_sizes(parameter.sharded, gather_group.size())[gather_group.rank()]
    local = local_tensor(parameter.sharded.data).numel()
    if local != expected:
        raise ValueError(
            f"The shard of the parameter ({parameter.name}) has ({local}) elements, but torch.chunk gives "
            f"({expected}). Distribute the parameter with distribute_tensor(), whose Shard(0) chunks follow "
            "torch.chunk."
        )


def _chunk_width(sharded: nn.Parameter, parts: int) -> int:
    """Returns the number of elements of the padded chunk of each rank of a ``Shard(0)`` parameter.

    Every rank holds a padded chunk of this size, so the collectives need no uneven variants.

    Args:
        sharded: The sharded parameter.
        parts: The number of ranks of the gather dimension.

    Returns:
        The number of elements of the chunk.
    """
    return _shard_sizes(sharded, parts)[0]


def _shard_sizes(sharded: nn.Parameter, parts: int) -> list[int]:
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
