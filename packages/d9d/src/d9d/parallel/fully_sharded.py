from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Partial, Replicate, Shard

from .placement import distribute_parameters


def parallelize_fsdp(module: nn.Module, mesh: DeviceMesh):
    """Shards the parameters of a module for Fully Sharded Data Parallel (FSDP).

    Each parameter becomes a ``DTensor`` with ``Shard(0)`` over ``mesh``. The ``ParameterRuntime`` gathers the
    parameters for the regions that use them and reduce-scatters their gradients.

    Args:
        module: The module to shard.
        mesh: The device mesh to shard over, with one dimension whose ranks take different data.

    Raises:
        ValueError: If the mesh does not have exactly one named dimension, or if a parameter is already a ``DTensor``.
    """
    names = mesh.mesh_dim_names
    if mesh.ndim != 1 or names is None:
        raise ValueError(
            f"The mesh ({None if names is None else [str(name) for name in names]}) must have exactly one named "
            "dimension for FSDP. For HSDP, use parallelize_hsdp()."
        )
    distribute_parameters(
        module, mesh, [Shard(0)], compute_placements=[Replicate()], compute_grad_placements=[Partial()]
    )
