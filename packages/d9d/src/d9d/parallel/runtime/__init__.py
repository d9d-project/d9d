"""Data parallelism with weight gathers and gradient reductions around the regions of a module."""

from .bound import BoundParameters
from .coordinator import ParameterRuntime
from .module import BackwardKind, BackwardPass, ForwardPass, ModuleParameters, Region

__all__ = [
    "BackwardKind",
    "BackwardPass",
    "BoundParameters",
    "ForwardPass",
    "ModuleParameters",
    "ParameterRuntime",
    "Region",
]
