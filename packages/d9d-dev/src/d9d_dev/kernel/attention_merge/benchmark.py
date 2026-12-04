import functools

import torch
import triton
from d9d.kernel.attention_merge import attention_sink_gradient, merge_attention

from d9d_dev.kernel.attention_merge.reference_impl import attention_sink_gradient_torch, merge_attention_torch

_NUM_HEADS, _HEAD_DIM = 32, 128

_MERGE_PROVIDERS = {
    "d9d": merge_attention,
    "torch-eager": merge_attention_torch,
    "torch-compile": torch.compile(merge_attention_torch),
}
_SINK_PROVIDERS = {
    "d9d": attention_sink_gradient,
    "torch-eager": attention_sink_gradient_torch,
    "torch-compile": torch.compile(attention_sink_gradient_torch),
}


def _benchmark(name: str, providers: dict) -> triton.testing.Benchmark:
    return triton.testing.Benchmark(
        x_names=["total_q"],
        x_vals=[2**i for i in range(11, 17)],  # 2K to 64K queries
        line_arg="provider",
        line_vals=list(providers),
        line_names=list(providers),
        styles=[("blue", "-"), ("red", "--"), ("green", "-")],
        ylabel="GB/s",
        plot_name=name,
        args={},
    )


def _gbps(total_bytes: int, ms: float) -> float:
    return (total_bytes * 1e-9) / (ms * 1e-3)


def run_benchmark():
    @triton.testing.perf_report([_benchmark("merge_attention_bf16", _MERGE_PROVIDERS)])
    def benchmark_merge(total_q: int, provider: str) -> tuple[float, ...]:
        out_a = torch.randn(total_q, _NUM_HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        out_b = torch.randn_like(out_a)
        lse_a = torch.randn(_NUM_HEADS, total_q, device="cuda")
        lse_b = torch.randn_like(lse_a)
        sink = torch.randn(_NUM_HEADS, 1, device="cuda")
        fn = functools.partial(_MERGE_PROVIDERS[provider], out_a, lse_a, out_b, lse_b, sink, torch.bfloat16)
        ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])
        # Read two bf16 outputs and write one. The log-sum-exps are 1/64 of that and left out.
        total_bytes = 3 * 2 * out_a.numel()
        return _gbps(total_bytes, ms), _gbps(total_bytes, max_ms), _gbps(total_bytes, min_ms)

    @triton.testing.perf_report([_benchmark("attention_sink_gradient_bf16", _SINK_PROVIDERS)])
    def benchmark_sink(total_q: int, provider: str) -> tuple[float, ...]:
        out = torch.randn(total_q, _NUM_HEADS, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        grad_out = torch.randn_like(out)
        lse = torch.randn(_NUM_HEADS, total_q, device="cuda")
        sink = torch.randn(_NUM_HEADS, 1, device="cuda")
        fn = functools.partial(_SINK_PROVIDERS[provider], out, lse, grad_out, None, sink)
        ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])
        # Read the bf16 output and its gradient.
        total_bytes = 2 * 2 * out.numel()
        return _gbps(total_bytes, ms), _gbps(total_bytes, max_ms), _gbps(total_bytes, min_ms)

    benchmark_merge.run(save_path=None, show_plots=False, print_data=True)
    benchmark_sink.run(save_path=None, show_plots=False, print_data=True)


if __name__ == "__main__":
    run_benchmark()
