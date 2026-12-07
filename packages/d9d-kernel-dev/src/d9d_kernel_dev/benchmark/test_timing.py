import pytest
import torch

from d9d_kernel_dev.benchmark import measure


@pytest.mark.local
def test_measure_callable_that_waits_for_gpu():
    x = torch.randn(1 << 20, device="cuda")
    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        # .item() waits for the GPU, so the host time includes the sleep before the run, whatever its length.
        return (x * 2).sum().item()

    timing = measure(fn, warmup_ms=1.0, repeat_ms=1.0, min_repeats=3)

    assert 0 < timing.low_ms <= timing.median_ms <= timing.high_ms
    # Six runs estimate the run time, and a run takes at least the shortest sleep of 0.2 ms, so there are at most five
    # warmup runs and five measured runs per pass. Two passes at most: one with the short sleep, one with a longer one.
    assert calls <= 6 + 5 + 2 * 5
