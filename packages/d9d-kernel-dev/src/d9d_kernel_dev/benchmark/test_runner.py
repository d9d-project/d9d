import json
from typing import ClassVar

import pytest
import torch

from d9d_kernel_dev.benchmark import MEMORY_THROUGHPUT, KernelBenchmark, Mode, run_benchmark


class _DoubleBenchmark(KernelBenchmark):
    name = "double"
    dtype = torch.float32
    metric = MEMORY_THROUGHPUT
    modes = (Mode.forward,)
    x_name = "n"
    x_values = (1024, 2048)
    configs = ({"width": 64},)
    providers: ClassVar = {"first": lambda x: x * 2, "second": lambda x: x + x}

    def __init__(self, fail_at=None):
        self.timed = []
        self._fail_at = fail_at

    def build_inputs(self, x, config, requires_grad):
        if (x, len(self.timed)) == self._fail_at:
            raise KeyboardInterrupt
        self.timed.append(x)
        return {"x": torch.randn(x, config["width"], device="cuda")}

    def work(self, mode, x, config):
        return 2 * x * config["width"] * 4


def _points(path):
    results = json.loads(path.read_text())
    return {(entry["provider"], point["x"]): point for entry in results["series"] for point in entry["points"]}


@pytest.mark.local
def test_run_benchmark_saves_each_point_and_resumes(tmp_path):
    # The run stops at the fourth point, the second one of the second provider.
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(_DoubleBenchmark(fail_at=(2048, 3)), tmp_path)
    path = next((tmp_path / "double").glob("*.json"))
    interrupted = _points(path)
    assert set(interrupted) == {("first", 1024), ("first", 2048), ("second", 1024)}

    resumed = _DoubleBenchmark()
    run_benchmark(resumed, tmp_path, resume=True)
    assert resumed.timed == [2048]
    points = _points(path)
    assert set(points) == {*interrupted, ("second", 2048)}
    assert all(points[key] == point for key, point in interrupted.items())

    fresh = _DoubleBenchmark()
    run_benchmark(fresh, tmp_path)
    assert fresh.timed == [1024, 2048, 1024, 2048]
    # Each provider allocates only its fp32 output.
    assert all(point["extra_mib"] == x * 64 * 4 / 2**20 for (_, x), point in _points(path).items())
