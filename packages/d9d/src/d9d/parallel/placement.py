import dataclasses

from torch import Tensor, nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard, distribute_tensor

from d9d.dist_context import DATA_SHARD_DIMS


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
            case Shard():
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


def distribute_parameters(module: nn.Module, mesh: DeviceMesh, placements: tuple[Placement, ...]):
    """Turns the parameters of a module into ``DTensor`` objects with the given placements.

    The module still computes with local tensors, because the ``ParameterRuntime`` puts them into it. A parameter that
    several submodules hold stays one parameter.

    Args:
        module: The module.
        mesh: The device mesh.
        placements: The placements of the parameters, one per mesh dimension.

    Raises:
        ValueError: If a parameter is already a ``DTensor``.
    """
    distributed: dict[nn.Parameter, nn.Parameter] = {}
    for module_name, submodule in module.named_modules(remove_duplicate=False):
        for name, param in list(submodule.named_parameters(recurse=False, remove_duplicate=False)):
            if param not in distributed:
                if isinstance(param, DTensor):
                    raise ValueError(
                        f"The parameter ({f'{module_name}.{name}'.lstrip('.')}) is already a DTensor. Place the "
                        "parameters of a module once."
                    )
                distributed[param] = nn.Parameter(
                    distribute_tensor(param.data, mesh, placements), requires_grad=param.requires_grad
                )
            submodule.register_parameter(name, distributed[param])


def require_data_shard_dim(name: str):
    """Checks that data parallelism can shard parameters along a mesh dimension.

    Args:
        name: The name of the mesh dimension.

    Raises:
        ValueError: If the dimension is not in ``DATA_SHARD_DIMS``.
    """
    # The runtime would leave a shard along another dimension to the layer, which would take it for the whole weight.
    if name not in DATA_SHARD_DIMS:
        raise ValueError(
            f"The mesh dimension ({name}) is not a data shard dimension. Shard along one of "
            f"({sorted(DATA_SHARD_DIMS)})."
        )
