from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.distributed.tensor.parallel import ParallelStyle, parallelize_module

from d9d.parallel import distribute_parameters

from .grouped_linear import GroupedLinear
from .layer import MoELayer


class ShardMoESparseExpertsParallel(ParallelStyle):
    """Parallel style that shards the experts of an ``MoELayer`` along one mesh dimension.

    Every ``GroupedLinear`` weight in the layer is sharded along the expert dimension on the shard
    mesh dimension and replicated on the other mesh dimensions. If the shard dimension has more than
    one rank, the style also enables the layer's distributed token dispatch over that dimension.
    """

    def __init__(self, shard_dim_name: str):
        """Constructs the ``ShardMoESparseExpertsParallel`` object.

        Args:
            shard_dim_name: The name of the mesh dimension to shard the experts along.
        """
        self._shard_dim_name = shard_dim_name

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        if not isinstance(module, MoELayer):
            raise TypeError(f"module ({type(module).__name__}) must be a MoELayer for ShardMoESparseExpertsParallel.")

        mesh_dim_names = device_mesh.mesh_dim_names
        if mesh_dim_names is None:
            raise ValueError("Expert sharding requires a device mesh with named dimensions.")

        if device_mesh[self._shard_dim_name].size() > 1:
            module.enable_distributed_communicator(device_mesh.get_group(self._shard_dim_name))

        placements = [Shard(0) if name == self._shard_dim_name else Replicate() for name in mesh_dim_names]
        # The layer computes with the experts of its shard, and the other dimensions sum their gradients.
        compute_grad_placements = [Shard(0) if name == self._shard_dim_name else Partial() for name in mesh_dim_names]
        for submod in module.modules():
            if isinstance(submod, GroupedLinear):
                distribute_parameters(
                    submod,
                    device_mesh,
                    placements,
                    compute_placements=placements,
                    compute_grad_placements=compute_grad_placements,
                )

        return module


def parallelize_expert_parallel(module: MoELayer, mesh_experts: DeviceMesh, expert_shard_dim: str):
    """Places the sparse experts of an MoE layer for expert parallelism.

    The experts are sharded along ``expert_shard_dim`` and replicated along the other mesh dimensions, which sum
    their gradients. If ``expert_shard_dim`` has more than one rank, the layer sends the tokens to their experts with
    DeepEP. The router and the shared expert, if any, are dense layers: place them like the other dense layers, e.g.
    with ``parallelize_hsdp()`` on the dense mesh.

    Args:
        module: The MoE layer to parallelize.
        mesh_experts: The device mesh to distribute the experts over. The runtime sums the gradients along every
            dimension except ``expert_shard_dim``, so the ranks of those dimensions must take different data.
        expert_shard_dim: The name of the mesh dimension to shard the experts along.

    Raises:
        TypeError: If ``module`` is not an ``MoELayer``.
        ValueError: If the device mesh has no dimension names, or if a parameter of the experts is already a
            ``DTensor``.
    """
    parallelize_module(module, mesh_experts, ShardMoESparseExpertsParallel(shard_dim_name=expert_shard_dim))
