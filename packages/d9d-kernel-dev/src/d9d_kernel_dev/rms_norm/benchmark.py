# Benchmarks rms_norm against other implementations and saves the results for the docs. Run it from the root of
# the repository with:
#   uv run python -m d9d_kernel_dev.rms_norm.benchmark docs/kernel/benchmark
import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import torch
from d9d_kernel.rms_norm import rms_norm

from d9d_kernel_dev.benchmark import MEMORY_THROUGHPUT, KernelBenchmark, Mode, run_benchmark
from d9d_kernel_dev.rms_norm.reference_impl import rms_norm_liger_kernel, rms_norm_torch, rms_norm_torch_functional


class RmsNormBenchmark(KernelBenchmark):
    name = "rms_norm"
    dtype = torch.bfloat16
    metric = MEMORY_THROUGHPUT
    modes = (Mode.forward, Mode.backward)
    x_name = "n_tokens"
    x_values = (512, 1024, 2048, 4096, 8192, 16384, 32768)
    configs = tuple(
        {"hidden_size": hidden_size}
        for hidden_size in (
            128,  # head dim of Qwen3 235B
            256,  # head dim of Qwen3.5 397B
            1024,  # BERT large
            4096,  # Qwen3 235B and Qwen3.5 397B
            7168,  # DeepSeek V3.2
        )
    )
    providers: ClassVar[Mapping[str, Callable[..., torch.Tensor]]] = {
        "d9d": rms_norm,
        "torch-eager": rms_norm_torch,
        "torch-compile": torch.compile(rms_norm_torch),
        "torch-functional": rms_norm_torch_functional,
        "liger-kernel": rms_norm_liger_kernel,
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        hidden_size = config["hidden_size"]
        inputs = torch.randn((x, hidden_size), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        weight = torch.ones((hidden_size,), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        return {"x": inputs, "weight": weight, "eps": 1e-6, "zero_centered": False}

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        # The forward pass reads the input and writes the output. The backward pass reads the input and the output
        # gradient and writes the input gradient. The weight is too small to count.
        element_bytes = self.dtype.itemsize
        accesses = {Mode.forward: 2, Mode.backward: 3, Mode.forward_backward: 5}[mode]
        return accesses * element_bytes * x * config["hidden_size"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmarks rms_norm against other implementations.")
    parser.add_argument("output_dir", type=Path, help="The directory of the results of all kernels.")
    run_benchmark(RmsNormBenchmark(), parser.parse_args().output_dir)
