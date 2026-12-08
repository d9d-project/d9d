"""Run with python -m d9d_kernel_dev.sparse_attention.benchmark docs/kernel/benchmark."""

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import torch
from d9d_kernel.compressed import compressed_attention
from d9d_kernel.dsa import indexed_attention
from d9d_kernel.msa import select_blocks
from d9d_kernel.msa.scores import block_index_scores
from d9d_kernel.qsa import block_scores

from d9d_kernel_dev.benchmark import KernelBenchmark, Metric, Mode, relative_l2, run_from_command_line
from d9d_kernel_dev.compressed.reference_impl import compressed_attention_torch
from d9d_kernel_dev.dsa.reference_impl import indexed_attention_torch, selected_dots_torch
from d9d_kernel_dev.msa.reference_impl import block_maxima_torch, closed_block_scores_torch
from d9d_kernel_dev.qsa.reference_impl import block_scores_torch


def _indexed(q, k, v, indices):
    return indexed_attention(q, k, v, indices, None, q.size(-1) ** -0.5)


def _block_scores(q, k, lo, hi):
    return block_scores(q, k, lo, hi, 0, q.size(1), k.size(1))


def _indexed_torch(q, k, v, indices):
    return indexed_attention_torch(q, k, v, indices, None, q.size(-1) ** -0.5)


def _block_scores_torch(q, k, lo, hi):
    return block_scores_torch(q, k, lo, hi, torch.arange(q.size(1), device=q.device), k.size(1))


def _index_scores_torch(q, k, ids, block):
    return selected_dots_torch(q, k.unsqueeze(2), ids).squeeze(2)


def _select_blocks_torch(q, k, block, count):
    values, ids = closed_block_scores_torch(q, k, block).topk(count - 1, sorted=False)
    current = (torch.arange(q.size(1), device=q.device) // block)[None, :, None, None].expand(*ids.shape[:-1], 1)
    return torch.cat((ids.masked_fill(values.isneginf(), -1), current), -1).int()


def _tensor(*shape: int, requires_grad: bool) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)


class _SparseBenchmark(KernelBenchmark):
    dtype = torch.bfloat16
    metric = Metric("Query throughput", "queries/s", 1)
    modes = (Mode.forward, Mode.backward, Mode.forward_backward)
    x_name = "sequence_length"
    x_values = (1024, 2048, 4096)

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        return x

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(out)

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        args = {
            key: value.detach().float().requires_grad_(value.requires_grad)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for key, value in inputs.items()
        }
        out = self.providers["torch"](**args)
        result = {"out": out.detach()}
        if output_grad is not None:
            leaves = {
                key: value for key, value in args.items() if isinstance(value, torch.Tensor) and value.requires_grad
            }
            result.update(
                zip(leaves, torch.autograd.grad(out, tuple(leaves.values()), output_grad.float()), strict=True)
            )
        return result

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        return {key: relative_l2(actual[key], ref) for key, ref in reference.items()}


class IndexedAttentionBenchmark(_SparseBenchmark):
    name = "indexed_sparse_attention"
    configs = ({"top_k": 256}, {"top_k": 2048})
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {"d9d": _indexed, "torch": _indexed_torch}

    def build_inputs(self, x, config, requires_grad):
        pos = torch.arange(x, device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(7)
        ranks = torch.rand(x, x, device="cuda", generator=generator)
        ranks.masked_fill_(pos > pos[:, None], -1)
        values, indices = ranks.topk(min(x, config["top_k"]), sorted=False)
        indices = indices.masked_fill_(values < 0, -1).int().unsqueeze(0)
        return {
            "q": _tensor(1, x, 8, 128, requires_grad=requires_grad),
            "k": _tensor(1, x, 2, 128, requires_grad=requires_grad),
            "v": _tensor(1, x, 2, 128, requires_grad=requires_grad),
            "indices": indices,
        }


class QwenBlockScoresBenchmark(_SparseBenchmark):
    name = "qsa_block_scores"
    modes = (Mode.forward,)
    configs = ({"block_size": 4},)
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {"d9d": _block_scores, "torch": _block_scores_torch}

    def build_inputs(self, x, config, requires_grad):
        block = config["block_size"]
        hi = (torch.arange(x, device="cuda", dtype=torch.int32) + 1) // block
        return {
            "q": _tensor(1, x, 4, 128, requires_grad=False),
            "k": _tensor(1, x // block, 128, requires_grad=False),
            "lo": torch.zeros_like(hi),
            "hi": hi,
        }

    def errors(self, actual, reference):
        out, ref = actual["out"], reference["out"]
        visible = ref.isfinite()
        return {
            "scores": relative_l2(out[visible], ref[visible]),
            "mask_mismatch": (out.isneginf() != ref.isneginf()).float().mean().item(),
        }


class MiniMaxIndexScoresBenchmark(_SparseBenchmark):
    name = "msa_index_scores"
    configs = ({"block_size": 128, "blocks": 4},)
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": block_index_scores,
        "torch": _index_scores_torch,
    }

    def build_inputs(self, x, config, requires_grad):
        block = config["block_size"]
        rows = torch.arange(x, device="cuda", dtype=torch.int32)
        starts = (
            (rows // block)[:, None] - torch.arange(config["blocks"] - 1, -1, -1, device="cuda", dtype=torch.int32)
        ) * block
        ids = (starts[:, :, None] + torch.arange(block, device="cuda", dtype=torch.int32)).flatten(1)
        ids = ids.masked_fill((ids < 0) | (ids > rows[:, None]), -1)
        return {
            "q": _tensor(1, x, 1, 128, requires_grad=requires_grad),
            "k": _tensor(1, x, 128, requires_grad=False).float().requires_grad_(requires_grad),
            "ids": ids[None],
            "block": block,
        }


class MiniMaxRoutingBenchmark(_SparseBenchmark):
    name = "msa_block_selection"
    modes = (Mode.forward,)
    configs = ({"block": 128, "count": 4},)
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": select_blocks,
        "torch": _select_blocks_torch,
    }

    def build_inputs(self, x, config, requires_grad):
        return {"q": _tensor(1, x, 2, 128, requires_grad=False), "k": _tensor(1, x, 128, requires_grad=False), **config}

    def reference(self, inputs, output_grad):
        return {
            "out": _select_blocks_torch(**inputs),
            "scores": block_maxima_torch(inputs["q"], inputs["k"], inputs["block"]),
        }

    def errors(self, actual, reference):
        def selected_values(ids):
            history = ids[..., :-1]
            return (
                reference["scores"]
                .gather(-1, history.clamp_min(0).long())
                .masked_fill(history < 0, -torch.inf)
                .sort()
                .values
            )

        got, want = selected_values(actual["out"]), selected_values(reference["out"])
        visible = want.isfinite()
        return {
            "scores": relative_l2(got.masked_fill(got.isneginf(), 0)[visible], want[visible]),
            "padding": (got.isneginf() != want.isneginf()).float().mean().item(),
            "current": (actual["out"][..., -1] != reference["out"][..., -1]).float().mean().item(),
        }


class CompressedAttentionBenchmark(_SparseBenchmark):
    name = "compressed_sparse_attention"
    configs = ({"ratio": 4, "window": 128}, {"ratio": 128, "window": 128})
    providers: ClassVar[Mapping[str, Callable[..., Any]]] = {
        "d9d": compressed_attention,
        "torch": compressed_attention_torch,
    }

    def build_inputs(self, x, config, requires_grad):
        ratio = config["ratio"]
        ids = None
        if ratio == 4:
            hi = (torch.arange(x, device="cuda", dtype=torch.int32) + 1) // ratio
            ids = (hi[:, None] - 1 - torch.arange(64, device="cuda", dtype=torch.int32)).clamp_min_(-1)[None]
        return {
            "q": _tensor(1, x, 8, 128, requires_grad=requires_grad),
            "local": _tensor(1, x, 128, requires_grad=requires_grad),
            "compressed": _tensor(1, x // ratio, 128, requires_grad=requires_grad),
            "ids": ids,
            "sink": torch.randn(8, device="cuda", requires_grad=requires_grad),
            **config,
        }


if __name__ == "__main__":
    run_from_command_line(
        "Benchmarks sparse attention kernels against PyTorch.",
        [
            IndexedAttentionBenchmark(),
            QwenBlockScoresBenchmark(),
            MiniMaxIndexScoresBenchmark(),
            MiniMaxRoutingBenchmark(),
            CompressedAttentionBenchmark(),
        ],
    )
