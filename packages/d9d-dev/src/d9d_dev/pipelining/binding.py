from collections.abc import Generator, Mapping
from contextlib import contextmanager

from d9d.dist_context import DATA_SHARD_DIMS
from d9d.parallel.runtime import BoundParameters, GradientBuckets, ModuleBinding, ParameterRuntime
from d9d.pipelining.api import parameter_group_roots
from torch import nn


@contextmanager
def bind_stages(
    modules: Mapping[int, nn.Module], training: bool = True
) -> Generator[tuple[BoundParameters, dict[int, ModuleBinding]], None, None]:
    """Registers the stages of a rank with a parameter runtime and binds it for the block.

    The block gets the bound parameters and the binding of each stage, keyed by the stage index. The gradients of the
    sharded parameters exist only until the block ends.
    """
    runtime = ParameterRuntime(
        gather_dims=DATA_SHARD_DIMS, gradients=GradientBuckets(local_size_mib=32) if training else None
    )
    for module in modules.values():
        runtime.register(module, parameter_group_roots(module))
    with runtime.bind() as bound:
        bound.zero_grad()
        yield bound, {index: bound.module(module) for index, module in modules.items()}
