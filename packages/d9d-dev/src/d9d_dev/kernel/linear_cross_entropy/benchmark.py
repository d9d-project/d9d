# Benchmarks linear_cross_entropy over the number of tokens, for several hidden and vocabulary sizes. Run it with:
#   uv run python -m d9d_dev.kernel.linear_cross_entropy.benchmark
# The plots go to logs/benchmark/linear_cross_entropy.
import functools
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import torch
import triton
from cut_cross_entropy import linear_cross_entropy as cut_cross_entropy
from d9d.kernel.linear_cross_entropy import linear_cross_entropy
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

from d9d_dev.kernel.linear_cross_entropy.reference_impl import linear_cross_entropy_torch


class _Mode(StrEnum):
    forward = "forward"
    forward_backward = "forward_backward"


def _liger(hidden_states: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Liger Kernel computes the gradients in the forward pass, so it supports only a scalar loss. The mean loss,
    # broadcast to the tokens, gives the same gradients as a mean.
    loss = LigerFusedLinearCrossEntropyFunction.apply(
        hidden_states, weight, targets, None, None, -100, 0.0, 0.0, "mean"
    )
    return loss[0].expand(targets.shape)


_PROVIDERS: dict[str, Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "d9d, grad_threshold=2^-5": functools.partial(linear_cross_entropy, grad_threshold=2**-5),
    "d9d, grad_threshold=2^-3": functools.partial(linear_cross_entropy, grad_threshold=2**-3),
    "d9d, exact": functools.partial(linear_cross_entropy, grad_threshold=0.0),
    "cce, default filter": functools.partial(cut_cross_entropy, reduction="none"),
    "cce, no filter": functools.partial(cut_cross_entropy, reduction="none", filter_eps=None),
    "torch-eager": linear_cross_entropy_torch,
    "torch-compile": torch.compile(linear_cross_entropy_torch),
    "liger-kernel": _liger,
}
_STYLES = [
    ("purple", "-"),
    ("purple", ":"),
    ("purple", "--"),
    ("orange", "-"),
    ("orange", "--"),
    ("red", "--"),
    ("green", "-"),
    ("lightblue", "-"),
]


def _zipf_inputs(n_tokens: int, hidden_size: int, vocab_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Random logits make every tile equally light, so the skipped share would not resemble a trained model. These
    # logits add a Zipf prior over the vocabulary and a per-token boost of the target. On Qwen3-1.7B hidden states,
    # grad_threshold=2^-5 keeps 27% of the tiles and the median p_target is 0.24. Here it keeps 30% at 0.25.
    gen = torch.Generator(device="cuda").manual_seed(0)
    log_prior = -1.2 * torch.log(torch.arange(1, vocab_size + 1, device="cuda", dtype=torch.float32))
    targets = torch.multinomial(torch.softmax(log_prior, 0), n_tokens, replacement=True, generator=gen)
    weight = torch.randn(vocab_size, hidden_size, device="cuda", generator=gen) / hidden_size**0.5
    weight[:, 0] = log_prior / 8
    hidden_states = torch.randn(n_tokens, hidden_size, device="cuda", generator=gen) * 0.5
    hidden_states += torch.rand(n_tokens, 1, device="cuda", generator=gen) * 8 * weight[targets]
    hidden_states[:, 0] = 8
    return hidden_states.bfloat16(), weight.bfloat16(), targets


def run_benchmark():
    shapes = [(1024, 151936), (2048, 151936), (4096, 151936), (7168, 151936), (4096, 32000), (4096, 262144)]
    configs = [
        triton.testing.Benchmark(
            x_names=["n_tokens"],
            x_vals=[1024, 2048, 4096, 8192, 16384],
            line_arg="provider",
            line_vals=list(_PROVIDERS),
            line_names=list(_PROVIDERS),
            styles=_STYLES,
            ylabel="TFLOPS",
            plot_name=f"linear_cross_entropy_{mode}_D{hidden_size}_V{vocab_size}",
            args={"mode": mode, "hidden_size": hidden_size, "vocab_size": vocab_size},
        )
        for mode in _Mode
        for hidden_size, vocab_size in shapes
    ]

    @triton.testing.perf_report(configs)
    def benchmark(n_tokens: int, hidden_size: int, vocab_size: int, mode: _Mode, provider: str) -> tuple[float, ...]:
        # Without the reset, torch.compile() reuses the kernels that it tuned for the first shape.
        torch.compiler.reset()
        torch.cuda.empty_cache()
        hidden_states, weight, targets = _zipf_inputs(n_tokens, hidden_size, vocab_size)
        hidden_states.requires_grad_(mode == _Mode.forward_backward)
        weight.requires_grad_(mode == _Mode.forward_backward)
        grad_loss = torch.full((n_tokens,), 1 / n_tokens, device="cuda")
        fn = _PROVIDERS[provider]

        def step() -> None:
            match mode:
                case _Mode.forward:
                    with torch.no_grad():
                        fn(hidden_states, weight, targets)
                case _Mode.forward_backward:
                    fn(hidden_states, weight, targets).backward(grad_loss)

        try:
            ms, min_ms, max_ms = triton.testing.do_bench(
                step, quantiles=[0.5, 0.2, 0.8], grad_to_none=[hidden_states, weight]
            )
        except torch.OutOfMemoryError:
            return float("nan"), float("nan"), float("nan")

        # The FLOPs of the matmuls without fusion: one in the forward pass, two in the backward pass.
        flops = (2 if mode == _Mode.forward else 6) * n_tokens * hidden_size * vocab_size

        def tflops(ms: float) -> float:
            return flops * 1e-12 / (ms * 1e-3)

        return tflops(ms), tflops(max_ms), tflops(min_ms)

    save_dir = Path("logs") / "benchmark" / "linear_cross_entropy"
    save_dir.mkdir(exist_ok=True, parents=True)
    benchmark.run(save_path=save_dir, show_plots=False, print_data=True)


if __name__ == "__main__":
    run_benchmark()
