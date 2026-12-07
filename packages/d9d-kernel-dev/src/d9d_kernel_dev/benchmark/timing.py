import bisect
import dataclasses
import functools
import time
from collections.abc import Callable

import torch
from torch.autograd import DeviceType
from torch.autograd.profiler_util import FunctionEvent
from torch.profiler import ProfilerActivity, profile, record_function


@dataclasses.dataclass(frozen=True)
class Timing:
    """The run time of a callable on the GPU, in milliseconds.

    Attributes:
        median_ms: The median over the runs.
        low_ms: The 20th percentile over the runs.
        high_ms: The 80th percentile over the runs.
    """

    median_ms: float
    low_ms: float
    high_ms: float


# The names of the profiler ranges that mark the start and the end of each timed run on the GPU.
_FLUSH_RANGE = "d9d_benchmark_flush"
_SLEEP_RANGE = "d9d_benchmark_sleep"

# The shortest time that the GPU sleeps before each timed run.
_MIN_SLEEP_MS = 0.2


@functools.cache
def _sleep_cycles_per_ms(device: int) -> float:
    # Measures the clock of the GPU, so that a sleep lasts the requested time on any GPU.
    cycles = 1_000_000
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(cycles)
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    torch.cuda.synchronize(device)
    return cycles / start.elapsed_time(end)


def _run_times_ms(events: list[FunctionEvent]) -> list[float]:
    # A run is every GPU operation between the end of its sleep and the start of the next flush. The ranges of the
    # flush and the sleep come from the main thread, but a backward pass launches its kernels from the autograd
    # thread, so its kernels are found by time and not by range.
    gpu_events = sorted(
        (event for event in events if event.device_type == DeviceType.CUDA), key=lambda event: event.time_range.start
    )
    sleep_ends = [event.time_range.end for event in gpu_events if event.name == _SLEEP_RANGE]
    flush_starts = [event.time_range.start for event in gpu_events if event.name == _FLUSH_RANGE]
    operations = [event for event in gpu_events if event.name not in {_FLUSH_RANGE, _SLEEP_RANGE}]
    operation_starts = [event.time_range.start for event in operations]

    times = []
    for sleep_end, next_flush_start in zip(sleep_ends, flush_starts[1:], strict=True):
        run = operations[
            bisect.bisect_left(operation_starts, sleep_end) : bisect.bisect_left(operation_starts, next_flush_start)
        ]
        if not run:
            raise RuntimeError("The timed callable runs nothing on the GPU.")
        times.append((max(event.time_range.end for event in run) - run[0].time_range.start) * 1e-3)
    return times


def measure(
    fn: Callable[[], object],
    setup: Callable[[], None] | None = None,
    warmup_ms: float = 25.0,
    repeat_ms: float = 100.0,
    min_repeats: int = 10,
) -> Timing:
    """Measures the GPU run time of a callable.

    Each run starts with a cold L2 cache, so the inputs come from GPU memory. The time of a run is the span from the
    start of its first GPU operation to the end of its last one, as the CUDA profiler reports it.

    The GPU sleeps before each run while the host launches the callable, so the time is the time of the kernels
    alone, as in a model whose host runs ahead of the GPU. A callable that waits for the GPU, e.g. in ``.item()``,
    launches the rest of its kernels after the wait, and the time includes the gaps between them.

    Args:
        fn: The callable to time.
        setup: A callable that runs before each run, outside the timed region, e.g. to drop gradients.
        warmup_ms: The time to spend on runs before the measurement.
        repeat_ms: The time to spend on the measured runs.
        min_repeats: The minimum number of measured runs.

    Returns:
        The statistics of the run time.
    """
    # Reading a buffer of twice the L2 size evicts the inputs of the previous run from the L2 cache. A write, such as
    # zero_(), would also evict them, but it leaves dirty lines that the timed run then writes back to GPU memory.
    l2_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).L2_cache_size
    flush = torch.zeros(2 * l2_bytes // 4, dtype=torch.float32, device="cuda")
    sleep_cycles_per_ms = _sleep_cycles_per_ms(torch.cuda.current_device())
    sleep_ms = _MIN_SLEEP_MS

    def run() -> float:
        # Returns the time that the host needs to launch fn, in milliseconds.
        if setup is not None:
            setup()
        with record_function(_FLUSH_RANGE):
            flush.sum()
        # Without the sleep, a GPU that waits for the host to launch fn would count the wait. PyTorch has no public
        # kernel that keeps the GPU busy for a given time.
        with record_function(_SLEEP_RANGE):
            torch.cuda._sleep(int(sleep_ms * sleep_cycles_per_ms))
        start = time.perf_counter()
        fn()
        return (time.perf_counter() - start) * 1e3

    # A few runs estimate the time of one run, which sets the number of warmup and measured runs.
    estimate_start = torch.cuda.Event(enable_timing=True)
    estimate_end = torch.cuda.Event(enable_timing=True)
    run()
    torch.cuda.synchronize()
    estimate_start.record()
    for _ in range(5):
        run()
    estimate_end.record()
    torch.cuda.synchronize()
    estimate_ms = max(estimate_start.elapsed_time(estimate_end) / 5, 1e-3)

    for _ in range(max(1, int(warmup_ms / estimate_ms))):
        run()

    n_repeats = max(min_repeats, int(repeat_ms / estimate_ms))
    for _ in range(2):
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            host_ms = [run() for _ in range(n_repeats)]
            # The flush after the last run marks its end.
            with record_function(_FLUSH_RANGE):
                flush.sum()
            torch.cuda.synchronize()
        # The profiler slows down the host. If the host launched fn slower than the GPU slept, the GPU waited for it,
        # so the runs repeat once with twice the sleep. If the host is still slower, fn waits for the GPU itself, e.g.
        # in .item(), so its host time grows with the sleep and no sleep hides its launches. Then the runs stand.
        slow_host_ms = sorted(host_ms)[int(0.9 * (len(host_ms) - 1))]
        if slow_host_ms < sleep_ms:
            break
        sleep_ms = 2 * slow_host_ms

    times = torch.tensor(_run_times_ms(profiler.events()))
    low, median, high = torch.quantile(times, torch.tensor([0.2, 0.5, 0.8])).tolist()
    return Timing(median_ms=median, low_ms=low, high_ms=high)
