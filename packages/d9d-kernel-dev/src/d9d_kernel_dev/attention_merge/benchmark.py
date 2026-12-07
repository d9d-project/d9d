# Benchmarks the attention merge kernels against PyTorch and saves the results for the docs. Run it from the root of
# the repository with:
#   uv run python -m d9d_kernel_dev.attention_merge.benchmark docs/kernel/benchmark
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import torch
from d9d_kernel.attention_merge import attention_sink_gradient, merge_attention

from d9d_kernel_dev.attention_merge.reference_impl import attention_sink_gradient_torch, merge_attention_torch
from d9d_kernel_dev.benchmark import MEMORY_THROUGHPUT, KernelBenchmark, Mode, relative_l2, run_from_command_line

# The kernels read and write rows of one query and head, so only total_q * num_heads matters, not the split.
_NUM_HEADS = 32


class _AttentionMergeBenchmark(KernelBenchmark):
    dtype = torch.bfloat16
    metric = MEMORY_THROUGHPUT
    modes = (Mode.forward,)
    x_name = "total_q"
    x_values = (2048, 4096, 8192, 16384, 32768, 65536)
    configs = tuple(
        {"head_dim": head_dim}
        for head_dim in (
            64,  # small models
            128,  # Qwen3, values of DeepSeek V3 MLA
            192,  # queries and keys of DeepSeek V3 MLA
            256,  # Qwen3.5
        )
    )

    def _output(self, x: int, config: Mapping[str, int]) -> torch.Tensor:
        return torch.randn(x, _NUM_HEADS, config["head_dim"], device="cuda", dtype=self.dtype)

    def _bytes_per_output(self, x: int, config: Mapping[str, int]) -> int:
        return self.dtype.itemsize * x * _NUM_HEADS * config["head_dim"]

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(out)


class MergeBenchmark(_AttentionMergeBenchmark):
    name = "attention_merge"
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": merge_attention,
        "torch-eager": merge_attention_torch,
        "torch-compile": torch.compile(merge_attention_torch),
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        out_a = self._output(x, config)
        lse_a = torch.randn(_NUM_HEADS, x, device="cuda")
        return {
            "out_a": out_a,
            "lse_a": lse_a,
            "out_b": torch.randn_like(out_a),
            "lse_b": torch.randn_like(lse_a),
            "sink": torch.randn(_NUM_HEADS, 1, device="cuda"),
            "dtype": self.dtype,
        }

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        # Reads two outputs and writes one. The log-sum-exps are 1/head_dim of that and left out.
        return 3 * self._bytes_per_output(x, config)

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        # The reference merges in fp32 and keeps the merged output in fp32.
        return {"out": merge_attention_torch(**{**inputs, "dtype": torch.float32})}

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        (out, lse), (reference_out, reference_lse) = actual["out"], reference["out"]
        return {"out": relative_l2(out, reference_out), "lse": relative_l2(lse, reference_lse)}


class SinkGradientBenchmark(_AttentionMergeBenchmark):
    name = "attention_sink_gradient"
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": attention_sink_gradient,
        "torch-eager": attention_sink_gradient_torch,
        "torch-compile": torch.compile(attention_sink_gradient_torch),
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        out = self._output(x, config)
        return {
            "out": out,
            "lse": torch.randn(_NUM_HEADS, x, device="cuda"),
            "grad_out": torch.randn_like(out),
            "grad_lse": None,
            "sink": torch.randn(_NUM_HEADS, 1, device="cuda"),
        }

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        # Reads the output and its gradient.
        return 2 * self._bytes_per_output(x, config)

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        # The sink is fp32, so the reference keeps its gradient in fp32.
        return {"out": attention_sink_gradient_torch(**inputs)}

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        return {"out": relative_l2(actual["out"], reference["out"])}


if __name__ == "__main__":
    run_from_command_line(
        "Benchmarks the attention merge kernels against PyTorch.", [MergeBenchmark(), SinkGradientBenchmark()]
    )
