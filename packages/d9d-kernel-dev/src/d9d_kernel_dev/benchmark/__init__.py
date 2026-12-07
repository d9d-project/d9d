"""Benchmarks of the kernels against other implementations, with results that the docs render as charts."""

from .runner import (
    COMPUTE_THROUGHPUT,
    MEMORY_THROUGHPUT,
    KernelBenchmark,
    Metric,
    Mode,
    relative_l2,
    run_benchmark,
    run_from_command_line,
)
from .timing import Timing, measure

__all__ = [
    "COMPUTE_THROUGHPUT",
    "MEMORY_THROUGHPUT",
    "KernelBenchmark",
    "Metric",
    "Mode",
    "Timing",
    "measure",
    "relative_l2",
    "run_benchmark",
    "run_from_command_line",
]
