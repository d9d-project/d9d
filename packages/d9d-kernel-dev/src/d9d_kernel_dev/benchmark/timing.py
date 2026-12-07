import dataclasses
import functools
from collections.abc import Callable

import torch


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


# The time that the GPU sleeps before each timed run. It must exceed the time that the host needs to launch the
# callable, e.g. the Python and autograd code and the Triton launcher.
_SLEEP_MS = 0.2


@functools.cache
def _sleep_cycles(device: int) -> int:
    # Measures the clock of the GPU, so that the sleep lasts _SLEEP_MS on any GPU.
    cycles = 1_000_000
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(cycles)
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    torch.cuda.synchronize(device)
    return int(cycles * _SLEEP_MS / start.elapsed_time(end))


def measure(
    fn: Callable[[], object],
    setup: Callable[[], None] | None = None,
    warmup_ms: float = 25.0,
    repeat_ms: float = 100.0,
    min_repeats: int = 10,
) -> Timing:
    """Measures the GPU run time of a callable.

    Each run starts with a cold L2 cache, so the inputs come from GPU memory.
    Every run is timed on its own with CUDA events, so the statistics show the spread between runs.

    The GPU sleeps before each run while the host launches the callable, so the time is the time of the kernels
    alone, as in a model whose host runs ahead of the GPU.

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
    sleep_cycles = _sleep_cycles(torch.cuda.current_device())

    def run(start: torch.cuda.Event | None = None, end: torch.cuda.Event | None = None) -> None:
        if setup is not None:
            setup()
        flush.sum()
        # CUDA events also count the time that the GPU waits for the host to launch fn. The sleep hides it.
        # PyTorch has no public kernel that keeps the GPU busy for a given time.
        torch.cuda._sleep(sleep_cycles)
        if start is not None:
            start.record()
        fn()
        if end is not None:
            end.record()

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
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    torch.cuda.synchronize()
    for start, end in zip(starts, ends, strict=True):
        run(start, end)
    torch.cuda.synchronize()

    times = torch.tensor([start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)])
    low, median, high = torch.quantile(times, torch.tensor([0.2, 0.5, 0.8])).tolist()
    return Timing(median_ms=median, low_ms=low, high_ms=high)
