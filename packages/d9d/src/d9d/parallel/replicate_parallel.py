from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Partial, Replicate

from .placement import distribute_parameters


def parallelize_replicate(module: nn.Module, mesh: DeviceMesh):
    """Replicates the parameters of a module for data parallelism.

    Each parameter becomes a ``DTensor`` with ``Replicate`` placements on every mesh dimension. The
    ``ParameterRuntime`` sums the gradients across the replicas.

    Args:
        module: The module to parallelize.
        mesh: The device mesh to replicate the module over. The runtime sums the gradients along every dimension,
            so the ranks of each dimension must take different data.

    Raises:
        ValueError: If a parameter is already a ``DTensor``.
    """
    replicated = [Replicate()] * mesh.ndim
    distribute_parameters(
        module, mesh, replicated, compute_placements=replicated, compute_grad_placements=[Partial()] * mesh.ndim
    )
