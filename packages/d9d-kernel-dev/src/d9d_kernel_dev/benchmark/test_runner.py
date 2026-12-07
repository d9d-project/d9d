import json
from typing import ClassVar

import pytest
import torch

from d9d_kernel_dev.benchmark import MEMORY_THROUGHPUT, KernelBenchmark, Mode, relative_l2, run_benchmark


class _InPlaceDouble(torch.autograd.Function):
    # Writes the input gradient into the output gradient, as Liger Kernel does.
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        return grad.mul_(2)


class _DoubleBenchmark(KernelBenchmark):
    name = "double"
    dtype = torch.float32
    metric = MEMORY_THROUGHPUT
    modes = (Mode.forward_backward,)
    x_name = "n"
    x_values = (1024, 2048)
    configs = ({"width": 64},)
    # The second provider is off by 1e-3 relative to the reference, in its output and in its gradient.
    providers: ClassVar = {"exact": lambda x: x * 2, "off": lambda x: x * 2.002, "in_place": _InPlaceDouble.apply}

    def __init__(self, fail_at=None):
        self.timed = []
        self._fail_at = fail_at

    def build_inputs(self, x, config, requires_grad):
        if (x, len(self.timed)) == self._fail_at:
            raise KeyboardInterrupt
        self.timed.append(x)
        return {"x": torch.randn(x, config["width"], device="cuda", requires_grad=requires_grad)}

    def work(self, mode, x, config):
        return 2 * x * config["width"] * 4

    def output_grad(self, out):
        return torch.randn_like(out)

    def reference(self, inputs, output_grad):
        return {"out": inputs["x"].detach() * 2, "x": output_grad * 2}

    def errors(self, actual, reference):
        return {name: relative_l2(actual[name], value) for name, value in reference.items()}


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
    assert set(interrupted) == {("exact", 1024), ("exact", 2048), ("off", 1024)}

    resumed = _DoubleBenchmark()
    run_benchmark(resumed, tmp_path, resume=True)
    assert resumed.timed == [2048, 1024, 2048]
    points = _points(path)
    assert set(points) == {*interrupted, ("off", 2048), ("in_place", 1024), ("in_place", 2048)}
    assert all(points[key] == point for key, point in interrupted.items())

    fresh = _DoubleBenchmark()
    run_benchmark(fresh, tmp_path)
    assert fresh.timed == [1024, 2048] * 3
    for (provider, x), point in _points(path).items():
        # A call allocates its output and the gradient of its input.
        assert point["extra_mib"] == 2 * x * 64 * 4 / 2**20
        expected = 1e-3 if provider == "off" else 0.0
        assert point["errors"] == pytest.approx({"out": expected, "x": expected}, abs=1e-6)
