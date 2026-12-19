from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Replicate

from .placement import distribute_parameters


def parallelize_replicate(module: nn.Module, mesh: DeviceMesh):
    """Replicates the parameters of a module for data parallelism.

    Each parameter becomes a ``DTensor`` with ``Replicate`` placements on every mesh dimension. The
    ``ParameterRuntime`` sums the gradients across the replicas.

    Args:
        module: The module to parallelize.
        mesh: The device mesh to replicate the module over.
    """
    distribute_parameters(module, mesh, tuple(Replicate() for _ in range(mesh.ndim)))
