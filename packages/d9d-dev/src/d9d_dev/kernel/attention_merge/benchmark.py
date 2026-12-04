from collections.abc import Sequence
from typing import Any

import torch
from d9d.kernel.attention_merge import attention_sink_gradient, merge_attention

from d9d_dev.kernel.attention_merge.reference_impl import attention_sink_gradient_torch, merge_attention_torch
from d9d_dev.kernel.helper.benchmark import (
    BenchmarkMode,
    CommonKernelProvider,
    KernelProvider,
    TritonBenchmarkRunner,
    TritonBenchmarkSpec,
)

# The kernels read and write rows of one query and head, so only total_q * num_heads matters, not the split.
_NUM_HEADS = 32


class _AttentionMergeSpec(TritonBenchmarkSpec):
    @property
    def x_name(self) -> str:
        return "total_q"

    @property
    def x_vals(self) -> Sequence[int]:
        return [2048, 4096, 8192, 16384, 32768, 65536]

    @property
    def configurations(self) -> list[dict[str, Any]]:
        return [
            {"head_dim": head_dim}
            for head_dim in (
                64,  # small models
                128,  # qwen3, values of deepseek v3 MLA
                192,  # queries and keys of deepseek v3 MLA
                256,  # qwen3.5
            )
        ]


class _MergeSpec(_AttentionMergeSpec):
    def build_inputs(self, total_q: int, head_dim: int, **params: Any) -> dict[str, Any]:
        out_a = torch.randn(total_q, _NUM_HEADS, head_dim, device="cuda", dtype=torch.bfloat16)
        lse_a = torch.randn(_NUM_HEADS, total_q, device="cuda")
        return {
            "out_a": out_a,
            "lse_a": lse_a,
            "out_b": torch.randn_like(out_a),
            "lse_b": torch.randn_like(lse_a),
            "sink": torch.randn(_NUM_HEADS, 1, device="cuda"),
            "dtype": torch.bfloat16,
        }

    def total_bytes(self, mode: BenchmarkMode, total_q: int, head_dim: int, **params: Any) -> int:
        # Read two bf16 outputs and write one. The log-sum-exps are 1/head_dim of that and left out.
        return 3 * 2 * total_q * _NUM_HEADS * head_dim


class _SinkGradientSpec(_AttentionMergeSpec):
    def build_inputs(self, total_q: int, head_dim: int, **params: Any) -> dict[str, Any]:
        out = torch.randn(total_q, _NUM_HEADS, head_dim, device="cuda", dtype=torch.bfloat16)
        return {
            "out": out,
            "lse": torch.randn(_NUM_HEADS, total_q, device="cuda"),
            "grad_out": torch.randn_like(out),
            "grad_lse": None,
            "sink": torch.randn(_NUM_HEADS, 1, device="cuda"),
        }

    def total_bytes(self, mode: BenchmarkMode, total_q: int, head_dim: int, **params: Any) -> int:
        # Read the bf16 output and its gradient.
        return 2 * 2 * total_q * _NUM_HEADS * head_dim


if __name__ == "__main__":
    TritonBenchmarkRunner(
        name="attention_merge",
        providers=[
            KernelProvider(name=CommonKernelProvider.D9D, kernel=merge_attention),
            KernelProvider(name=CommonKernelProvider.TORCH_EAGER, kernel=merge_attention_torch),
            KernelProvider(
                name=CommonKernelProvider.TORCH_COMPILE, kernel=merge_attention_torch, run_torch_compile=True
            ),
        ],
        has_backward=False,
        spec=_MergeSpec(),
    ).run()
    TritonBenchmarkRunner(
        name="attention_sink_gradient",
        providers=[
            KernelProvider(name=CommonKernelProvider.D9D, kernel=attention_sink_gradient),
            KernelProvider(name=CommonKernelProvider.TORCH_EAGER, kernel=attention_sink_gradient_torch),
            KernelProvider(
                name=CommonKernelProvider.TORCH_COMPILE, kernel=attention_sink_gradient_torch, run_torch_compile=True
            ),
        ],
        has_backward=False,
        spec=_SinkGradientSpec(),
    ).run()
