from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Partial, Replicate, Shard

from .placement import distribute_parameters


def parallelize_hsdp(module: nn.Module, mesh: DeviceMesh, shard_dim: str):
    """Places the parameters of a module for Hybrid Sharded Data Parallel (HSDP).

    It shards the parameters along ``shard_dim`` and replicates them along every other mesh dimension. It skips
    dimensions of size 1. The ``ParameterRuntime`` gathers the shards and reduces the gradients.

    Args:
        module: The module to parallelize.
        mesh: The device mesh to distribute the module over. The runtime reduces the gradients along every
            dimension, so the ranks of each dimension must take different data.
        shard_dim: The name of the mesh dimension to shard along. All other dimensions are replication dimensions.

    Raises:
        ValueError: If the device mesh has no dimension names, if it has no ``shard_dim``, or if a parameter is already
            a ``DTensor``.
    """
    names = mesh.mesh_dim_names
    if names is None:
        raise ValueError("parallelize_hsdp() requires a device mesh with named dimensions.")
    if shard_dim not in names:
        # Without the dimension, the parameters would silently become full replicas.
        raise ValueError(
            f"The mesh ({[str(name) for name in names]}) has no dimension ({shard_dim}). Pass the shard dimension of "
            "the mesh."
        )

    # A sub-mesh keeps the order of the mesh dimensions, so Shard(0) goes to the position of shard_dim.
    dims = tuple(name for name in names if mesh[name].size() > 1)
    if not dims:
        return
    distribute_parameters(
        module,
        mesh[dims],
        [Shard(0) if name == shard_dim else Replicate() for name in dims],
        compute_placements=[Replicate()] * len(dims),
        compute_grad_placements=[Partial()] * len(dims),
    )
