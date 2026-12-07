# Benchmarks linear_cross_entropy against Cut Cross-Entropy, Liger Kernel and PyTorch and saves the results for the
# docs. Run it from the root of the repository with:
#   uv run python -m d9d_kernel_dev.linear_cross_entropy.benchmark docs/kernel/benchmark
import functools
import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import torch
from cut_cross_entropy import linear_cross_entropy as cut_cross_entropy
from d9d_kernel.linear_cross_entropy import linear_cross_entropy
from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
from transformers import AutoModelForCausalLM, AutoTokenizer

from d9d_kernel_dev.benchmark import COMPUTE_THROUGHPUT, KernelBenchmark, Mode, relative_l2, run_from_command_line
from d9d_kernel_dev.linear_cross_entropy.reference_impl import linear_cross_entropy_torch


def _cce(hidden_states: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    return cut_cross_entropy(hidden_states, weight, targets, reduction="none", **kwargs)


def _liger(hidden_states: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    # Liger Kernel computes the gradients in the forward pass, so it supports only a scalar loss. The mean loss,
    # broadcast to the tokens, gets the same gradients as the per-token loss with the gradient 1 / n_tokens.
    loss = LigerFusedLinearCrossEntropyFunction.apply(
        hidden_states, weight, targets, None, None, -100, 0.0, 0.0, "mean"
    )
    return loss[0].expand(targets.shape)


# Which logit tiles a kernel can skip depends on where the softmax mass lies, and random inputs put it in the wrong
# places. So the inputs are the final hidden states and the output projections of real models. Each model is chosen
# for its hidden and vocabulary sizes.
_MODELS = {
    (1024, 151936): "Qwen/Qwen3-0.6B",
    (2048, 151936): "Qwen/Qwen3-1.7B",
    (2560, 151936): "Qwen/Qwen3-4B",
    (2048, 248320): "Qwen/Qwen3.5-2B",
}
_N_TOKENS = (1024, 2048, 4096, 8192, 16384)
_SEQUENCE_LENGTH = 2048
# Chunks that keep the fp32 logits of the reference and the fp64 rows of an error at about 1 GiB.
_REFERENCE_CHUNK_TOKENS = 1024
_ERROR_CHUNK_ROWS = 65536
_CACHE_DIR = Path.home() / ".cache" / "d9d-kernel-dev" / "linear_cross_entropy"


def _docs_texts() -> list[str]:
    # The text is the documentation of d9d: English prose with code. The benchmark runs from the root of the
    # repository.
    docs = sorted(Path("docs").glob("**/*.md"))
    if not docs:
        raise FileNotFoundError("No docs/**/*.md found. Run the benchmark from the root of the repository.")
    return [doc.read_text(encoding="utf-8") for doc in docs]


@torch.no_grad()
def _record_model_inputs(model_name: str, texts: list[str], n_tokens: int, path: Path) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ids = []
    for text in texts:
        ids += [*tokenizer(text)["input_ids"], tokenizer.eos_token_id]
    if len(ids) <= n_tokens:
        raise ValueError(
            f"The documentation has {len(ids)} tokens, fewer than n_tokens ({n_tokens}) + 1. Lower the largest "
            "x value of the benchmark."
        )
    ids = torch.tensor(ids[: n_tokens + 1], device="cuda")

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()
    hidden_states = []
    for start in range(0, n_tokens, _SEQUENCE_LENGTH):
        # The last hidden state is the output of the final norm, the input of the output projection.
        out = model(ids[None, start : start + _SEQUENCE_LENGTH], output_hidden_states=True, logits_to_keep=1)
        hidden_states.append(out.hidden_states[-1][0].cpu())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "hidden_states": torch.cat(hidden_states),
            "weight": model.get_output_embeddings().weight.cpu(),
            "targets": ids[1:].cpu(),
        },
        path,
    )


@functools.cache
def _model_inputs(model_name: str) -> dict[str, torch.Tensor]:
    # Running a model takes minutes, so its inputs are saved once per model, text and number of tokens.
    texts = _docs_texts()
    n_tokens = max(_N_TOKENS)
    key = hashlib.sha256("\0".join([*texts, str(n_tokens)]).encode()).hexdigest()[:16]
    path = _CACHE_DIR / f"{model_name.replace('/', '--')}-{key}.pt"
    if not path.exists():
        _record_model_inputs(model_name, texts, n_tokens, path)
    return torch.load(path)


class _LinearCrossEntropyBenchmark(KernelBenchmark):
    dtype = torch.bfloat16
    metric = COMPUTE_THROUGHPUT
    x_name = "n_tokens"
    x_values = _N_TOKENS
    configs = tuple({"hidden_size": hidden_size, "vocab_size": vocab_size} for hidden_size, vocab_size in _MODELS)

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        inputs = _model_inputs(_MODELS[config["hidden_size"], config["vocab_size"]])
        return {
            "hidden_states": inputs["hidden_states"][:x].cuda().requires_grad_(requires_grad),
            "weight": inputs["weight"].cuda().requires_grad_(requires_grad),
            "targets": inputs["targets"][:x].cuda(),
        }

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        # The gradient of the mean loss, as in training.
        return torch.full_like(out, 1 / out.numel())

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        # The logits of all tokens take gigabytes in fp32, so the reference runs over chunks of tokens.
        hidden_states = inputs["hidden_states"].detach()
        weight = inputs["weight"].detach().float()
        targets = inputs["targets"]
        loss = torch.empty(targets.shape, device="cuda")
        grad_hidden = torch.empty_like(hidden_states, dtype=torch.float32)
        grad_weight = torch.zeros_like(weight)
        for start in range(0, len(targets), _REFERENCE_CHUNK_TOKENS):
            rows = slice(start, start + _REFERENCE_CHUNK_TOKENS)
            chunk = hidden_states[rows].float()
            log_probs = torch.log_softmax(chunk @ weight.T, dim=-1)
            chunk_targets = targets[rows]
            loss[rows] = -log_probs.gather(1, chunk_targets[:, None]).squeeze(1)
            if output_grad is None:
                continue
            grad_logits = log_probs.exp_()
            grad_logits[torch.arange(len(chunk_targets), device="cuda"), chunk_targets] -= 1
            grad_logits *= output_grad[rows, None].float()
            grad_hidden[rows] = grad_logits @ weight
            grad_weight.addmm_(grad_logits.T, chunk)
        if output_grad is None:
            return {"out": loss}
        return {"out": loss, "hidden_states": grad_hidden, "weight": grad_weight}

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        # Liger Kernel returns the mean loss for every token, so the loss compares by the mean, in nats.
        errors = {"loss": (actual["out"].float().mean() - reference["out"].mean()).abs().item()}
        if "weight" not in reference:
            return errors
        errors["hidden_states"] = relative_l2(actual["hidden_states"], reference["hidden_states"])
        # The weight gradient takes gigabytes in fp64, so its error sums over chunks of rows.
        error_square = reference_square = 0.0
        for start in range(0, len(reference["weight"]), _ERROR_CHUNK_ROWS):
            rows = slice(start, start + _ERROR_CHUNK_ROWS)
            expected = reference["weight"][rows].double()
            error_square += (actual["weight"][rows].double() - expected).square().sum().item()
            reference_square += expected.square().sum().item()
        errors["weight"] = (error_square / reference_square) ** 0.5
        return errors

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        # The FLOPs of the matmuls without fusion: one in the forward pass, two more in the backward pass.
        matmul = 2 * x * config["hidden_size"] * config["vocab_size"]
        return matmul if mode == Mode.forward else 3 * matmul


class ExactBenchmark(_LinearCrossEntropyBenchmark):
    name = "linear_cross_entropy"
    modes = (Mode.forward, Mode.forward_backward)
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": functools.partial(linear_cross_entropy, grad_threshold=0.0),
        "cce, no filter": functools.partial(_cce, filter_eps=None),
        "liger-kernel": _liger,
        "torch-eager": linear_cross_entropy_torch,
        "torch-compile": torch.compile(linear_cross_entropy_torch),
    }


class SkippingBenchmark(_LinearCrossEntropyBenchmark):
    name = "linear_cross_entropy_skipping"
    # The implementations skip logits only in the backward pass, so their forward pass takes the time of the exact one.
    modes = (Mode.forward_backward,)
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d, grad_threshold=2^-5": functools.partial(linear_cross_entropy, grad_threshold=2**-5),
        "cce, default filter": _cce,
    }


if __name__ == "__main__":
    run_from_command_line(
        "Benchmarks linear_cross_entropy against other implementations.", [ExactBenchmark(), SkippingBenchmark()]
    )
