import abc
import argparse
import dataclasses
import datetime as dt
import importlib.metadata
import json
import re
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch

from d9d_kernel_dev.benchmark.timing import Timing, measure


class Mode(StrEnum):
    """The passes that a benchmark times.

    Attributes:
        forward: The forward pass, without autograd.
        backward: The backward pass of a recorded forward pass.
        forward_backward: The forward and the backward pass together, as in training.
    """

    forward = "forward"
    backward = "backward"
    forward_backward = "forward_backward"


@dataclasses.dataclass(frozen=True)
class Metric:
    """The throughput that a benchmark reports, computed from the work of a call and its run time.

    Attributes:
        name: The name of the metric.
        unit: The unit of the metric.
        scale: The factor that turns the work per second into the unit.
    """

    name: str
    unit: str
    scale: float


MEMORY_THROUGHPUT = Metric(name="Memory throughput", unit="GB/s", scale=1e-9)
"""The bytes that a call reads and writes, per second. Use it for memory-bound kernels."""

COMPUTE_THROUGHPUT = Metric(name="Compute throughput", unit="TFLOPS", scale=1e-12)
"""The floating-point operations of a call, per second. Use it for compute-bound kernels."""


class KernelBenchmark(abc.ABC):
    """Abstract base class for the benchmark of one kernel against other implementations.

    A subclass sets the class attributes and builds the inputs. The runner times every provider on every point
    of the grid: each mode, each configuration and each value on the x axis.

    Attributes:
        name: The name of the kernel. It names the directory of the results.
        dtype: The dtype of the inputs.
        metric: The metric to report.
        modes: The passes to time.
        x_name: The name of the x axis, e.g. ``n_tokens``.
        x_values: The values on the x axis.
        configs: The configurations to time, e.g. ``{"hidden_size": 4096}``. Each gets its own chart.
        providers: The implementations to compare, by name. Each takes the inputs as keyword arguments.
    """

    name: str
    dtype: torch.dtype
    metric: Metric
    modes: Sequence[Mode]
    x_name: str
    x_values: Sequence[int]
    configs: Sequence[Mapping[str, int]]
    providers: Mapping[str, Callable[..., torch.Tensor]]

    @abc.abstractmethod
    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        """Builds the keyword arguments of the providers for one point of the grid."""

    @abc.abstractmethod
    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        """Returns the work of one call in the unit of the metric before scaling, e.g. bytes or FLOPs."""


def _step(
    fn: Callable[..., torch.Tensor], mode: Mode, inputs: dict[str, Any]
) -> tuple[Callable[[], object], Callable[[], None] | None]:
    # Returns the callable to time and the setup that runs before each call.
    leaves = [value for value in inputs.values() if isinstance(value, torch.Tensor) and value.requires_grad]

    def drop_grads() -> None:
        for leaf in leaves:
            leaf.grad = None

    match mode:
        case Mode.forward:

            def forward() -> None:
                with torch.no_grad():
                    fn(**inputs)

            return forward, None
        case Mode.backward:
            out = fn(**inputs)
            grad = torch.randn_like(out)
            return lambda: out.backward(grad, retain_graph=True), drop_grads
        case Mode.forward_backward:
            grad = torch.randn_like(fn(**inputs))
            return lambda: fn(**inputs).backward(grad), drop_grads
        case _:
            raise ValueError(f"Unknown mode ({mode}).")


def _extra_memory_bytes(step: Callable[[], object], setup: Callable[[], None] | None) -> int:
    # The peak of one call over the memory allocated before it: the inputs and, for the backward pass, the graph of the
    # forward pass. The call runs after the timed runs, so autotuning and compilation do not count.
    if setup is not None:
        setup()
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    step()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - allocated


def _measure_point(
    benchmark: KernelBenchmark, provider: str, mode: Mode, x: int, config: Mapping[str, int]
) -> tuple[Timing, int] | None:
    # Returns the run time and the extra memory of one call, or None if the provider ran out of memory.
    # Without the reset, torch.compile() reuses the kernels it tuned for the first shape.
    torch.compiler.reset()
    torch.cuda.empty_cache()
    try:
        inputs = benchmark.build_inputs(x, config, requires_grad=mode != Mode.forward)
        step, setup = _step(benchmark.providers[provider], mode, inputs)
        return measure(step, setup=setup), _extra_memory_bytes(step, setup)
    except torch.OutOfMemoryError:
        return None


def _round(value: float) -> float:
    return float(f"{value:.4g}")


def _device_slug(device_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", device_name.lower()).strip("-")


def _time_point(
    benchmark: KernelBenchmark, provider: str, mode: Mode, x: int, config: Mapping[str, int]
) -> dict[str, float] | None:
    # Returns the point of the results, or None if the provider ran out of memory.
    measured = _measure_point(benchmark, provider, mode, x, config)
    if measured is None:
        return None
    timing, extra_memory_bytes = measured
    work = benchmark.work(mode, x, config) * benchmark.metric.scale
    return {
        "x": x,
        "value": _round(work / (timing.median_ms * 1e-3)),
        "low": _round(work / (timing.high_ms * 1e-3)),
        "high": _round(work / (timing.low_ms * 1e-3)),
        "ms": _round(timing.median_ms),
        "extra_mib": _round(extra_memory_bytes / 2**20),
    }


def _save(path: Path, results: dict[str, Any]) -> None:
    # Write a new file and rename it, so that an interrupted write keeps the previous results.
    partial = path.with_suffix(".json.tmp")
    partial.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    partial.replace(path)


def _series_key(provider: str, mode: str, config: Mapping[str, int]) -> tuple[str, str, tuple[tuple[str, int], ...]]:
    return provider, mode, tuple(sorted(config.items()))


def _saved_points(path: Path) -> dict[tuple[str, str, tuple[tuple[str, int], ...]], dict[int, dict[str, float]]]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {
        _series_key(entry["provider"], entry["mode"], entry["config"]): {point["x"]: point for point in entry["points"]}
        for entry in saved["series"]
    }


def run_benchmark(benchmark: KernelBenchmark, output_dir: Path, resume: bool = False) -> Path:
    """Times every provider on the grid of a benchmark, prints the results and saves them.

    Each point also holds the extra memory of one call: its peak over the memory of the inputs, in MiB. The results
    are saved after each point, so an interrupted run keeps the points that it timed.

    Args:
        benchmark: The benchmark to run.
        output_dir: The directory of the results of all kernels, e.g. ``docs/kernel/benchmark``.
        resume: If ``True``, the points in the saved results are kept and only the missing points are timed.
            Otherwise, every point is timed again.

    Returns:
        The path of the saved results: ``<output_dir>/<name>/<device>.json``.
    """
    device_name = torch.cuda.get_device_name()
    kernel_dir = output_dir / benchmark.name
    kernel_dir.mkdir(parents=True, exist_ok=True)
    path = kernel_dir / f"{_device_slug(device_name)}.json"
    saved = _saved_points(path) if resume and path.exists() else {}

    series = []
    results = {
        "kernel": benchmark.name,
        "device": device_name,
        "dtype": str(benchmark.dtype).removeprefix("torch."),
        "metric": {"name": benchmark.metric.name, "unit": benchmark.metric.unit},
        "x_name": benchmark.x_name,
        "versions": {package: importlib.metadata.version(package) for package in ("d9d-kernel", "torch", "triton")},
        "date": dt.datetime.now(tz=dt.UTC).date().isoformat(),
        "series": series,
    }
    unit = benchmark.metric.unit
    rows = [f"{benchmark.name} on {device_name}, {benchmark.metric.name}, {unit}"]
    for mode in benchmark.modes:
        for config in benchmark.configs:
            rows.extend(
                (
                    f"\n{mode} {dict(config)}",
                    f"{benchmark.x_name:>12s} " + " ".join(f"{name:>16s}" for name in benchmark.providers),
                )
            )
            table: dict[int, list[str]] = {x: [] for x in benchmark.x_values}
            for provider in benchmark.providers:
                points = []
                series.append({"provider": provider, "mode": str(mode), "config": dict(config), "points": points})
                saved_series = saved.get(_series_key(provider, str(mode), config), {})
                for x in benchmark.x_values:
                    progress = f"{benchmark.name} {mode} {dict(config)} {provider} {benchmark.x_name}={x}:"
                    point = saved_series.get(x)
                    status = "saved" if point is not None else "timed"
                    if point is None:
                        point = _time_point(benchmark, provider, mode, x, config)
                    if point is None:
                        table[x].append(f"{'OOM':>16s}")
                        print(f"{progress} OOM", flush=True)  # ruff: ignore[print] - the benchmark reports its progress
                        continue
                    points.append(point)
                    table[x].append(f"{point['value']:>16.1f}")
                    # ruff: ignore[print] - the benchmark reports its progress
                    print(
                        f"{progress} {point['value']} {unit}, {point['ms']} ms, {point.get('extra_mib')} MiB, {status}",
                        flush=True,
                    )
                    _save(path, results)
            rows.extend(f"{x:>12d} " + " ".join(cells) for x, cells in table.items())
    print("\n".join(rows))  # ruff: ignore[print] - the benchmark reports its table to the terminal
    return path


def run_from_command_line(description: str, benchmarks: Sequence[KernelBenchmark]) -> None:
    """Parses the command line of a benchmark script and runs its benchmarks.

    The command line takes the directory of the results of all kernels and ``--resume``. See ``run_benchmark()``.

    Args:
        description: The description of the script.
        benchmarks: The benchmarks to run.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output_dir", type=Path, help="The directory of the results of all kernels.")
    parser.add_argument("--resume", action="store_true", help="Keep the saved points and time only the missing ones.")
    args = parser.parse_args()
    for benchmark in benchmarks:
        run_benchmark(benchmark, args.output_dir, resume=args.resume)
