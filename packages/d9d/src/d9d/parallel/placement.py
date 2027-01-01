import dataclasses
import math
from collections.abc import Sequence
from enum import Enum, auto
from typing import Protocol, cast, runtime_checkable

import torch
from torch import Tensor, nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Placement, Replicate, Shard, distribute_tensor

# ruff: ignore[import-private-name] - torch has no public placement for shards nested in another mesh order
from torch.distributed.tensor.placement_types import _StridedShard


@dataclasses.dataclass(frozen=True, slots=True)
class RegionPlacements:
    """The placements of a parameter inside the regions of the ``ParameterRuntime``, one per mesh dimension.

    The module computes with
    ``param.redistribute(mesh, compute_placements).to_local(grad_placements=compute_grad_placements)``.

    Attributes:
        compute_placements: How the module sees the parameter inside a region.
        compute_grad_placements: How the gradient of that tensor looks before the runtime reduces it.
    """

    compute_placements: tuple[Placement, ...]
    compute_grad_placements: tuple[Placement, ...]


@runtime_checkable
class _PlacedModule(Protocol):
    _d9d_region_placements: dict[str, RegionPlacements]


def marked_region_placements(module: nn.Module, name: str) -> RegionPlacements | None:
    """Returns the region placements of a parameter, as ``distribute_parameters()`` marked them on its module.

    Args:
        module: A module that holds the parameter.
        name: The name of the parameter in ``module``.

    Returns:
        The region placements, or ``None`` if no call marked the parameter.
    """
    if not isinstance(module, _PlacedModule):
        return None
    return module._d9d_region_placements.get(name)  # ruff: ignore[private-member-access] - owned by this module.


class DimCollective(Enum):
    """The work of the parameter runtime along one mesh dimension of a parameter.

    Attributes:
        GATHER: It gathers the shards for each region and reduce-scatters the gradients.
        SUM: It sums the gradients across the replicas.
        KEEP: It keeps the placement, because the module computes with it as is.
    """

    GATHER = auto()
    SUM = auto()
    KEEP = auto()


def dim_collectives(subject: str, placements: Sequence[Placement], region: RegionPlacements) -> list[DimCollective]:
    """Returns what the parameter runtime does along each mesh dimension of parameters.

    ``distribute_parameters()`` lists the supported combinations. A gathered dimension can also store a
    ``_StridedShard(0)``, see ``stored_placements()``. ``Shard`` dimensions are compared as given, so pass them
    normalized, as ``distribute_tensor()`` does.

    Args:
        subject: The parameters in the error message, e.g. ``"the parameter (weight)"``.
        placements: The placements of the parameters, one per mesh dimension.
        region: The region placements of the parameters.

    Returns:
        The collective of each mesh dimension.

    Raises:
        ValueError: If the lengths differ, if a dimension has an unsupported combination, or if the parameters are
            gathered along several dimensions.
    """
    _check_lengths(subject, placements, region)
    collectives = [
        _dim_collective(subject, placement, compute, grad)
        for placement, compute, grad in zip(
            placements, region.compute_placements, region.compute_grad_placements, strict=True
        )
    ]
    if collectives.count(DimCollective.GATHER) > 1:
        raise ValueError(
            f"The placements ({list(placements)}) of {subject} are gathered along several mesh dimensions, but the "
            "runtime gathers along one. Shard along one dimension with Shard(0)."
        )
    return collectives


def stored_placements(
    subject: str,
    placements: Sequence[Placement],
    collectives: Sequence[DimCollective],
    mesh: DeviceMesh,
    shape: torch.Size,
) -> tuple[Placement, ...]:
    """Returns the placements that store parameters, so that gathering their shards gives the tensor of a region.

    DTensor nests the shards of the mesh dimensions in mesh order. A ``Shard(0)`` that the module keeps along a later
    mesh dimension than the gathered one must split the rows first. So the gathered dimension stores a
    ``_StridedShard(0)`` in place of its ``Shard(0)``. The other placements stay.

    Args:
        subject: The parameters in the error message, e.g. ``"the parameter (weight)"``.
        placements: The placements of the parameters, one per mesh dimension. A gathered dimension has a ``Shard(0)``
            or a ``_StridedShard(0)``.
        collectives: The collectives of the placements, from ``dim_collectives()``.
        mesh: The device mesh of the parameters.
        shape: The shape of the parameters.

    Returns:
        The placements to store.

    Raises:
        ValueError: If a kept ``Shard(0)`` follows a gathered dimension of several ranks and dimension 0 does not
            divide by the product of the sizes of the kept ``Shard(0)`` dimensions.
    """
    if DimCollective.GATHER not in collectives:
        return tuple(placements)
    gathered = collectives.index(DimCollective.GATHER)
    # A mesh dimension of one rank splits nothing.
    kept = [
        mesh_dim
        for mesh_dim, placement in enumerate(placements)
        if mesh_dim != gathered and placement == Shard(0) and mesh.size(mesh_dim) > 1
    ]
    split_factor = math.prod(mesh.size(mesh_dim) for mesh_dim in kept if mesh_dim > gathered)
    stored = list(placements)
    stored[gathered] = Shard(0)
    # One gathered rank holds all rows of the region in any nesting order.
    if split_factor == 1 or mesh.size(gathered) == 1:
        return tuple(stored)
    # _StridedShard chunks the rows into split_factor pieces, and each piece into the gathered ranks. This gives the
    # nested chunks of DTensor when every kept shard gets the same number of rows.
    ranks = math.prod(mesh.size(mesh_dim) for mesh_dim in kept)
    if shape[0] % ranks:
        raise ValueError(
            f"The placements ({list(placements)}) of {subject} keep a Shard(0) after the gathered dimension. So its "
            f"rows ({shape[0]}) must divide by the product of the sizes of the kept Shard(0) dimensions ({ranks}). "
            f"Use a number of rows that is a multiple of {ranks}."
        )
    stored[gathered] = _StridedShard(0, split_factor=split_factor)
    return tuple(stored)


def _dim_collective(subject: str, placement: Placement, compute: Placement, grad: Placement) -> DimCollective:
    # The guards compare with Partial(), because a class pattern also matches its subclasses, e.g. _NormPartial.
    match placement, compute, grad:
        case Shard(dim=0) | _StridedShard(dim=0), Replicate(), Partial() if grad == Partial():
            return DimCollective.GATHER
        case Replicate(), Replicate(), Partial() if grad == Partial():
            return DimCollective.SUM
        case Replicate(), Replicate(), Replicate():
            return DimCollective.KEEP
        case Shard(), Shard(), Shard() if placement == compute == grad:
            return DimCollective.KEEP
        case _:
            raise ValueError(
                f"The placement ({placement!r}), the compute placement ({compute!r}) and the compute gradient "
                f"placement ({grad!r}) of {subject} are not supported. Gather a Shard(0) with Replicate() and "
                "Partial(), sum a Replicate() with Replicate() and Partial(), or keep the placement in both lists."
            )


def _check_lengths(subject: str, placements: Sequence[Placement], region: RegionPlacements):
    for name, given in (
        ("compute placements", region.compute_placements),
        ("compute gradient placements", region.compute_grad_placements),
    ):
        if len(given) != len(placements):
            raise ValueError(
                f"The {name} ({list(given)}) of {subject} have {len(given)} entries, but the placements "
                f"({list(placements)}) have {len(placements)}. Pass one placement per mesh dimension."
            )


@dataclasses.dataclass(kw_only=True, frozen=True)
class PlacementDims:
    """Mesh dimensions of a ``DTensor`` parameter, split by placement.

    Attributes:
        replicate_dim_names: The names of the mesh dimensions with a ``Replicate`` placement.
        shard_dim_names: The names of the mesh dimensions with a ``Shard`` placement.
    """

    replicate_dim_names: tuple[str, ...]
    shard_dim_names: tuple[str, ...]


def split_placement_dims(data: DTensor) -> PlacementDims:
    """Splits the mesh dimensions of a ``DTensor`` parameter into replicated and sharded ones.

    Args:
        data: The parameter tensor.

    Returns:
        The mesh dimensions by placement.

    Raises:
        ValueError: If the device mesh has no dimension names, or if a placement is neither ``Replicate`` nor
            ``Shard``.
    """
    mesh_dim_names = data.device_mesh.mesh_dim_names
    if mesh_dim_names is None:
        raise ValueError("The device mesh of a parameter has no dimension names. Build the mesh with mesh_dim_names.")

    replicate_dim_names: list[str] = []
    shard_dim_names: list[str] = []
    for dim_name, placement in zip(mesh_dim_names, data.placements, strict=True):
        match placement:
            case Replicate():
                replicate_dim_names.append(dim_name)
            case Shard() | _StridedShard():
                shard_dim_names.append(dim_name)
            case _:
                raise ValueError(f"Parameter placement ({placement}) is not supported. Use Replicate or Shard.")

    return PlacementDims(replicate_dim_names=tuple(replicate_dim_names), shard_dim_names=tuple(shard_dim_names))


def local_tensor(data: Tensor) -> Tensor:
    """Returns the local tensor of a ``DTensor``, or the tensor itself.

    Args:
        data: A ``DTensor`` or a plain tensor.

    Returns:
        The tensor on this rank.
    """
    return data.to_local() if isinstance(data, DTensor) else data


def dist_grad_from_local(data: DTensor, local_grad: Tensor) -> DTensor:
    """Builds a ``DTensor`` gradient over a local tensor, with the shape, stride and placements of a parameter.

    Args:
        data: The parameter.
        local_grad: The local gradient.

    Returns:
        A ``DTensor`` that views the local gradient.
    """
    return DTensor.from_local(
        local_grad, shape=data.shape, stride=data.stride(), device_mesh=data.device_mesh, placements=data.placements
    )


def distribute_parameters(
    module: nn.Module,
    mesh: DeviceMesh,
    placements: Sequence[Placement],
    *,
    compute_placements: Sequence[Placement],
    compute_grad_placements: Sequence[Placement],
):
    """Turns the parameters of a module into ``DTensor`` objects with the given placements.

    Inside the regions of the ``ParameterRuntime``, the module computes with
    ``param.redistribute(mesh, compute_placements).to_local(grad_placements=compute_grad_placements)``. After the
    step, the gradient has the placements of the parameter. The compute placements and the compute gradient
    placements are the region placements of the parameter. Along each mesh dimension, the runtime supports these
    combinations of the placement, the compute placement and the compute gradient placement:

    *   ``Shard(0)``, ``Replicate()``, ``Partial()``: it gathers the shards and reduce-scatters the gradients.
    *   ``Replicate()``, ``Replicate()``, ``Partial()``: it sums the gradients.
    *   ``Replicate()``, ``Replicate()``, ``Replicate()``: nothing, because the replicas compute the same gradients.
    *   ``Shard(k)``, ``Shard(k)``, ``Shard(k)``: nothing, because the module computes with its shard.

    It gathers along one dimension at most. Gathering the shards gives the tensor that the module computes with.
    So a kept ``Shard(0)`` along a later mesh dimension makes the gathered dimension store a ``_StridedShard(0)``.
    Dimension 0 of each parameter must then divide by the product of the sizes of the kept ``Shard(0)``
    dimensions. A parameter that several submodules hold stays one parameter.

    Args:
        module: The module.
        mesh: The device mesh.
        placements: How the parameters are stored, one per mesh dimension. On the gathered dimension, ``Shard(0)``
            means a chunk of the tensor that the module computes with.
        compute_placements: How the module sees the parameters inside a region, one per mesh dimension.
        compute_grad_placements: How the gradients of those tensors look before the runtime reduces them, one per
            mesh dimension.

    Raises:
        ValueError: If the runtime does not support the placements of a parameter, if a ``Shard`` names a dimension
            that a parameter does not have, if the rows of a parameter do not divide between its kept shards, or if
            a parameter is already a ``DTensor``. The module stays unchanged.
    """
    region = RegionPlacements(
        compute_placements=tuple(compute_placements), compute_grad_placements=tuple(compute_grad_placements)
    )
    if len(placements) != mesh.ndim:
        raise ValueError(
            f"The placements ({list(placements)}) of the module ({type(module).__name__}) have {len(placements)} "
            f"entries, but the mesh has {mesh.ndim} dimensions. Pass one placement per mesh dimension."
        )
    _check_lengths(f"the module ({type(module).__name__})", placements, region)
    # Check every parameter before the first one changes, so that an error leaves the module as it was.
    holders: list[tuple[nn.Module, str, nn.Parameter]] = []
    regions: dict[nn.Parameter, RegionPlacements] = {}
    stored: dict[nn.Parameter, tuple[Placement, ...]] = {}
    for module_name, submodule in module.named_modules(remove_duplicate=False):
        for name, param in submodule.named_parameters(recurse=False, remove_duplicate=False):
            path = f"{module_name}.{name}".lstrip(".")
            if isinstance(param, DTensor):
                raise ValueError(f"The parameter ({path}) is already a DTensor. Place the parameters of a module once.")
            if param not in regions:
                # distribute_tensor() turns Shard(-1) into Shard(ndim - 1), so the check compares the same forms.
                normalized = _normalized(placements, param.ndim)
                _check_shard_dims(f"the parameter ({path})", normalized, param.ndim)
                regions[param] = RegionPlacements(
                    compute_placements=_normalized(region.compute_placements, param.ndim),
                    compute_grad_placements=_normalized(region.compute_grad_placements, param.ndim),
                )
                subject = f"the parameter ({path})"
                collectives = dim_collectives(subject, normalized, regions[param])
                stored[param] = stored_placements(subject, normalized, collectives, mesh, param.shape)
            holders.append((submodule, name, param))

    placed_parameters: dict[nn.Parameter, nn.Parameter] = {}
    for submodule, name, param in holders:
        if param not in placed_parameters:
            placed = nn.Parameter(_distribute(param.data, mesh, stored[param]), requires_grad=param.requires_grad)
            # The gradient dtype belongs to the parameter, e.g. fp32 gradients of bf16 weights.
            placed.grad_dtype = param.grad_dtype
            placed_parameters[param] = placed
        submodule.register_parameter(name, placed_parameters[param])
        # The mark lives on the module, because nn.Module.to_empty() and .to() drop the attributes of a DTensor
        # parameter.
        _mark(submodule, name, regions[param])


def _distribute(tensor: Tensor, mesh: DeviceMesh, placements: Sequence[Placement]) -> Tensor:
    if not any(isinstance(placement, _StridedShard) for placement in placements):
        return distribute_tensor(tensor, mesh, placements)
    # distribute_tensor() scatters a _StridedShard only for even rows, so this function broadcasts the tensor of rank
    # 0 and splits it on each rank.
    full = distribute_tensor(tensor, mesh, [Replicate()] * mesh.ndim).to_local()
    return distribute_tensor(full, mesh, placements, src_data_rank=None)


def _normalized(placements: Sequence[Placement], ndim: int) -> tuple[Placement, ...]:
    return tuple(
        Shard(placement.dim + ndim) if isinstance(placement, Shard) and placement.dim < 0 else placement
        for placement in placements
    )


def _check_shard_dims(subject: str, placements: Sequence[Placement], ndim: int):
    for placement in placements:
        if isinstance(placement, Shard) and not 0 <= placement.dim < ndim:
            raise ValueError(
                f"The placement ({placement!r}) of {subject} shards dimension {placement.dim}, but the parameter "
                f"has {ndim} dimensions. Shard a dimension of the parameter, or place it in another call."
            )


def _mark(module: nn.Module, name: str, region: RegionPlacements):
    marked = cast(_PlacedModule, module)
    if not isinstance(module, _PlacedModule):
        marked._d9d_region_placements = {}  # ruff: ignore[private-member-access] - owned by this module.
    marked._d9d_region_placements[name] = region  # ruff: ignore[private-member-access] - owned by this module.
