# Benchmarks moe_permute and moe_unpermute against the code that d9d vendored from Megatron-LM and TransformerEngine
# before, and saves the results for the docs. Run it from the root of the repository with:
#   uv run python -m d9d_kernel_dev.moe_permute.benchmark docs/kernel/benchmark
import itertools
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import torch
from d9d_kernel.moe_permute import moe_permute, moe_unpermute

from d9d_kernel_dev.benchmark import MEMORY_THROUGHPUT, KernelBenchmark, Mode, relative_l2, run_from_command_line
from d9d_kernel_dev.moe_permute.reference_impl import moe_permute_torch, moe_unpermute_torch
from d9d_kernel_dev.moe_permute.vendored import fused_indices_to_multihot, moe_permute_with_probs, moe_unpermute_mask

_TOP_K = 8


def _permute_d9d(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, num_out_rows: int
) -> torch.Tensor:
    return moe_permute(x, topk_ids, topk_weights, num_experts, num_out_rows)[0]


def _permute_vendored(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, num_out_rows: int
) -> torch.Tensor:
    routing_map, probs = fused_indices_to_multihot(topk_ids, topk_weights, num_experts)
    return moe_permute_with_probs(x, probs, routing_map, num_out_tokens=num_out_rows)[0]


def _permute_torch(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, num_out_rows: int
) -> torch.Tensor:
    return moe_permute_torch(x, topk_ids, topk_weights, num_experts)[0]


def _unpermute_d9d(y: torch.Tensor, row_map: torch.Tensor, vendored_row_id_map: torch.Tensor) -> torch.Tensor:
    return moe_unpermute(y, row_map)


def _unpermute_vendored(y: torch.Tensor, row_map: torch.Tensor, vendored_row_id_map: torch.Tensor) -> torch.Tensor:
    return moe_unpermute_mask(y, vendored_row_id_map, restore_shape=torch.Size((row_map.shape[0], y.shape[1])))


def _unpermute_torch(y: torch.Tensor, row_map: torch.Tensor, vendored_row_id_map: torch.Tensor) -> torch.Tensor:
    return moe_unpermute_torch(y, row_map)


class _MoEPermuteBenchmarkBase(KernelBenchmark):
    dtype = torch.bfloat16
    metric = MEMORY_THROUGHPUT
    modes = (Mode.forward, Mode.backward)
    x_name = "n_tokens"
    x_values = (4096, 8192, 16384)
    configs = tuple(
        {"hidden_size": hidden_size, "num_experts": num_experts}
        for hidden_size, num_experts in itertools.product(
            (
                2048,  # Qwen3 30B-A3B
                4096,  # Qwen3 235B-A22B
                7168,  # DeepSeek V3
            ),
            (8, 32),  # local experts of one rank
        )
    )

    def _routing(self, num_tokens: int, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Each token picks top_k distinct experts. The vendored code reads wrong entries of non-contiguous ids.
        topk_ids = torch.rand(num_tokens, num_experts, device="cuda").argsort(dim=1)[:, :_TOP_K].contiguous()
        topk_weights = torch.rand(num_tokens, _TOP_K, device="cuda")
        return topk_ids, topk_weights

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        # Each pass reads or writes the tokens once and their top_k rows once. The routing is too small to count.
        accesses = {Mode.forward: 1, Mode.backward: 1, Mode.forward_backward: 2}[mode]
        return accesses * (1 + _TOP_K) * x * config["hidden_size"] * self.dtype.itemsize

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(out)

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        return {name: relative_l2(actual[name], value) for name, value in reference.items()}


class MoEPermuteBenchmark(_MoEPermuteBenchmarkBase):
    name = "moe_permute"
    providers: ClassVar[Mapping[str, Callable[..., torch.Tensor]]] = {
        "d9d": _permute_d9d,
        "megatron-te": _permute_vendored,
        "torch-eager": _permute_torch,
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        topk_ids, topk_weights = self._routing(x, config["num_experts"])
        tokens = torch.randn(x, config["hidden_size"], device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        return {
            "x": tokens,
            "topk_ids": topk_ids,
            "topk_weights": topk_weights,
            "num_experts": config["num_experts"],
            "num_out_rows": topk_ids.numel(),
        }

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        x = inputs["x"].detach().float().requires_grad_(output_grad is not None)
        out = moe_permute_torch(x, inputs["topk_ids"], inputs["topk_weights"], inputs["num_experts"])[0]
        if output_grad is None:
            return {"out": out}
        out.backward(output_grad.float())
        return {"out": out.detach(), "x": x.grad}


class MoEUnpermuteBenchmark(_MoEPermuteBenchmarkBase):
    name = "moe_unpermute"
    providers: ClassVar[Mapping[str, Callable[..., torch.Tensor]]] = {
        "d9d": _unpermute_d9d,
        "megatron-te": _unpermute_vendored,
        "torch-eager": _unpermute_torch,
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        num_experts, hidden_size = config["num_experts"], config["hidden_size"]
        topk_ids, topk_weights = self._routing(x, num_experts)
        num_rows = topk_ids.numel()
        # Each implementation gets the row map in its own format, built outside of the timed call.
        with torch.no_grad():
            tokens = torch.empty(x, hidden_size, device="cuda", dtype=self.dtype)
            row_map = moe_permute(tokens, topk_ids, topk_weights, num_experts, num_rows)[3]
            routing_map, probs = fused_indices_to_multihot(topk_ids, topk_weights, num_experts)
            vendored_row_id_map = moe_permute_with_probs(tokens, probs, routing_map, num_out_tokens=num_rows)[2]
        y = torch.randn(num_rows, hidden_size, device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        return {"y": y, "row_map": row_map, "vendored_row_id_map": vendored_row_id_map}

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        y = inputs["y"].detach().float().requires_grad_(output_grad is not None)
        out = moe_unpermute_torch(y, inputs["row_map"])
        if output_grad is None:
            return {"out": out}
        out.backward(output_grad.float())
        return {"out": out.detach(), "y": y.grad}


if __name__ == "__main__":
    run_from_command_line(
        "Benchmarks moe_permute and moe_unpermute against the vendored Megatron-LM and TransformerEngine code.",
        [MoEPermuteBenchmark(), MoEUnpermuteBenchmark()],
    )
