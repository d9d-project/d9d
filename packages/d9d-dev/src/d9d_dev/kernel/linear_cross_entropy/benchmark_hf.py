# Compares linear_cross_entropy with other implementations on the hidden states of a real model, because the share of
# skipped tiles depends on the distribution of the logits. Run it with:
#   uv run python -m d9d_dev.kernel.linear_cross_entropy.benchmark_hf [model] [n_tokens]
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from cut_cross_entropy import linear_cross_entropy as cut_cross_entropy
from d9d.kernel.linear_cross_entropy import linear_cross_entropy
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
from transformers import AutoModelForCausalLM, AutoTokenizer

from d9d_dev.kernel.linear_cross_entropy.reference_impl import linear_cross_entropy_torch


def _hidden_states(model_name: str, n_tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    docs = Path(__file__).parents[6] / "docs"
    text = "\n\n".join(path.read_text() for path in sorted(docs.rglob("*.md")))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    input_ids = tokenizer(text, return_tensors="pt").input_ids[0][: n_tokens + 1].cuda()
    if len(input_ids) <= n_tokens:
        raise ValueError(f"The documentation has only {len(input_ids)} tokens. Pass a smaller n_tokens.")

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()
    with torch.no_grad():
        hidden = torch.cat(
            [model.model(input_ids[None, i : i + 2048]).last_hidden_state[0] for i in range(0, n_tokens, 2048)]
        )
    return hidden, model.lm_head.weight.detach().clone(), input_ids[1:]


def _reference_grads(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, grad_loss: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The fp32 reference in chunks of tokens, so that it fits into memory.
    hidden_32 = hidden.float().requires_grad_()
    weight_32 = weight.float().requires_grad_()
    losses = []
    for start in range(0, len(targets), 1024):
        chunk = slice(start, start + 1024)
        loss = linear_cross_entropy_torch(hidden_32[chunk], weight_32, targets[chunk])
        (loss * grad_loss[chunk]).sum().backward()
        losses.append(loss.detach())
    return torch.cat(losses), hidden_32.grad, weight_32.grad


def run_benchmark(model_name: str, n_tokens: int):
    torch.backends.cuda.matmul.allow_tf32 = False
    hidden, weight, targets = _hidden_states(model_name, n_tokens)
    grad_loss = torch.full_like(targets, 1 / n_tokens, dtype=torch.float32)
    loss_ref, grad_hidden_ref, grad_weight_ref = _reference_grads(hidden, weight, targets, grad_loss)

    # Each provider returns the per-token loss, and the flag says whether its errors are comparable.
    providers: dict[str, tuple[Callable[[torch.Tensor, torch.Tensor], torch.Tensor], bool]] = {
        f"d9d, grad_threshold={threshold}": (
            lambda h, w, threshold=threshold: linear_cross_entropy(h, w, targets, grad_threshold=threshold),
            True,
        )
        for threshold in (2**-3, 2**-5, 0.0)
    }
    providers["torch-eager, bf16 logits"] = (lambda h, w: linear_cross_entropy_torch(h, w, targets), True)
    providers["cce, default filter"] = (lambda h, w: cut_cross_entropy(h, w, targets, reduction="none"), True)
    providers["cce, no filter"] = (
        lambda h, w: cut_cross_entropy(h, w, targets, reduction="none", filter_eps=None),
        True,
    )
    # Liger Kernel computes the gradients in the forward pass, so it supports only a scalar loss. Its mean loss is
    # broadcast to the tokens, which gives the same gradients as a mean.
    providers["liger-kernel, mean loss"] = (
        lambda h, w: LigerFusedLinearCrossEntropyFunction.apply(h, w, targets, None, None, -100, 0.0, 0.0, "mean")[
            0
        ].expand(n_tokens),
        False,
    )

    def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
        return ((actual.float() - expected).norm() / expected.norm()).item()

    rows = [
        f"{model_name}, {n_tokens} tokens, {torch.cuda.get_device_name()}",
        f"{'provider':32s} {'ms':>7s} {'extra MiB':>10s} {'loss err':>9s} {'hidden err':>11s} {'weight err':>11s}",
    ]
    for name, (provider, comparable) in providers.items():
        h = hidden.clone().requires_grad_()
        w = weight.clone().requires_grad_()

        def step(h: torch.Tensor = h, w: torch.Tensor = w, provider: Callable = provider) -> torch.Tensor:
            h.grad = w.grad = None
            loss = provider(h, w)
            (loss * grad_loss).sum().backward()
            return loss

        step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        memory_before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        for _ in range(5):
            loss = step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) / 5 * 1e3
        extra_mib = (torch.cuda.max_memory_allocated() - memory_before) / 2**20

        if comparable:
            errors = (
                relative_error(loss, loss_ref),
                relative_error(h.grad, grad_hidden_ref),
                relative_error(w.grad, grad_weight_ref),
            )
            errors_text = f"{errors[0]:9.1e} {errors[1]:11.1e} {errors[2]:11.1e}"
        else:
            errors_text = f"{'-':>9s} {'-':>11s} {'-':>11s}"
        rows.append(f"{name:32s} {ms:7.1f} {extra_mib:10.0f} {errors_text}")

    print("\n".join(rows))  # ruff: ignore[print] - the benchmark reports its table to the terminal


if __name__ == "__main__":
    run_benchmark(
        model_name=sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B",
        n_tokens=int(sys.argv[2]) if len(sys.argv) > 2 else 8192,
    )
