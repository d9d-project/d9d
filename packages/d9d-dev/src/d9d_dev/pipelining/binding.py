from collections.abc import Generator, Mapping
from contextlib import contextmanager

from d9d.parallel.runtime import BoundParameters, GradientBuckets, ParameterRuntime
from d9d.pipelining.api import parameter_group_roots
from torch import nn


@contextmanager
def bind_stages(
    modules: Mapping[int, nn.Module], gradients: GradientBuckets | None
) -> Generator[BoundParameters, None, None]:
    """Registers the stages of a rank with a parameter runtime and binds it for the block.

    The block gets the bound parameters. The gradients of the sharded parameters exist only until the block ends.
    """
    runtime = ParameterRuntime(gradients=gradients)
    for module in modules.values():
        runtime.register(module, parameter_group_roots(module))
    with runtime.bind() as bound:
        yield bound
