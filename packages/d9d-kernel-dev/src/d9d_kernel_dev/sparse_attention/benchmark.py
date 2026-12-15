# Benchmarks sparse attention kernels and saves the results for the docs. Run it from the root of
# the repository with:
#   uv run python -m d9d_kernel_dev.sparse_attention.benchmark docs/kernel/benchmark
from collections.abc import Callable, Mapping
from typing import Any, ClassVar

import torch
from d9d_kernel.sparse_attention import compressed_attention, indexed_attention

from d9d_kernel_dev.benchmark import COMPUTE_THROUGHPUT, KernelBenchmark, Mode, relative_l2, run_from_command_line
from d9d_kernel_dev.sparse_attention.reference_impl import compressed_attention_torch, indexed_attention_torch


class IndexedAttentionBenchmark(KernelBenchmark):
    name = "indexed_attention"
    dtype = torch.bfloat16
    metric = COMPUTE_THROUGHPUT
    modes = (Mode.forward, Mode.backward)
    x_name = "seq_len"
    x_values = (4096, 16384, 65536)
    configs = (
        {"heads": 32, "kv_heads": 2, "head_dim": 128, "v_head_dim": 128, "top_k": 512},
        {"heads": 16, "kv_heads": 1, "head_dim": 576, "v_head_dim": 512, "top_k": 512},
    )
    providers: ClassVar[Mapping[str, Callable[..., torch.Tensor]]] = {
        "d9d": indexed_attention,
        "torch-eager": indexed_attention_torch,
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        heads = config["heads"]
        kv_heads = config["kv_heads"]
        head_dim = config["head_dim"]
        v_head_dim = config["v_head_dim"]
        top_k = min(config["top_k"], x)
        q = torch.randn((1, x, heads, head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        k = torch.randn((1, x, kv_heads, head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        v = torch.randn((1, x, kv_heads, v_head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        pos = torch.arange(x, device="cuda", dtype=torch.int32)[:, None]
        offsets = torch.arange(top_k, device="cuda", dtype=torch.int32)[None, :]
        indices = (pos - offsets).clamp(min=-1).unsqueeze(0).contiguous()
        return {"q": q, "k": k, "v": v, "indices": indices, "scale": head_dim**-0.5}

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        top_k = min(config["top_k"], x)
        fwd_flops = 2.0 * x * config["heads"] * top_k * (config["head_dim"] + config["v_head_dim"])
        mult = {Mode.forward: 1.0, Mode.backward: 2.5, Mode.forward_backward: 3.5}[mode]
        return mult * fwd_flops

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(out)

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        requires_grad = output_grad is not None
        q = inputs["q"].detach().float().requires_grad_(requires_grad)
        k = inputs["k"].detach().float().requires_grad_(requires_grad)
        v = inputs["v"].detach().float().requires_grad_(requires_grad)
        out = indexed_attention_torch(q, k, v, inputs["indices"], scale=inputs["scale"])
        if output_grad is None:
            return {"out": out}
        out.backward(output_grad.float())
        return {"out": out.detach(), "q": q.grad, "k": k.grad, "v": v.grad}

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        return {name: relative_l2(actual[name], value) for name, value in reference.items()}


class CompressedAttentionBenchmark(KernelBenchmark):
    name = "compressed_attention"
    dtype = torch.bfloat16
    metric = COMPUTE_THROUGHPUT
    modes = (Mode.forward, Mode.backward)
    x_name = "seq_len"
    x_values = (4096, 16384, 65536)
    configs = ({"heads": 16, "head_dim": 128, "window": 128, "ratio": 4, "top_k": 512},)
    providers: ClassVar[Mapping[str, Callable[..., torch.Tensor]]] = {
        "d9d": compressed_attention,
        "torch-eager": compressed_attention_torch,
    }

    def build_inputs(self, x: int, config: Mapping[str, int], requires_grad: bool) -> dict[str, Any]:
        heads = config["heads"]
        head_dim = config["head_dim"]
        ratio = config["ratio"]
        comp_len = x // ratio
        top_k = min(config["top_k"], comp_len)
        q = torch.randn((1, x, heads, head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        local_kv = torch.randn((1, x, head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        comp_kv = torch.randn((1, comp_len, head_dim), device="cuda", dtype=self.dtype, requires_grad=requires_grad)
        sink = torch.zeros((heads,), device="cuda", dtype=torch.float32, requires_grad=requires_grad)
        visible = (torch.arange(x, device="cuda", dtype=torch.int32) + 1) // ratio
        offsets = torch.arange(top_k, device="cuda", dtype=torch.int32)[None, :]
        indices = (visible[:, None] - 1 - offsets).clamp(min=-1).unsqueeze(0).contiguous()
        return {
            "q": q,
            "local_kv": local_kv,
            "compressed_kv": comp_kv,
            "sink": sink,
            "window": config["window"],
            "ratio": ratio,
            "indices": indices,
            "scale": head_dim**-0.5,
        }

    def work(self, mode: Mode, x: int, config: Mapping[str, int]) -> float:
        attended = config["window"] + min(config["top_k"], x // config["ratio"])
        fwd_flops = 4.0 * x * config["heads"] * attended * config["head_dim"]
        mult = {Mode.forward: 1.0, Mode.backward: 2.5, Mode.forward_backward: 3.5}[mode]
        return mult * fwd_flops

    def output_grad(self, out: torch.Tensor) -> torch.Tensor:
        return torch.randn_like(out)

    def reference(self, inputs: Mapping[str, Any], output_grad: torch.Tensor | None) -> dict[str, Any]:
        requires_grad = output_grad is not None
        q = inputs["q"].detach().float().requires_grad_(requires_grad)
        local_kv = inputs["local_kv"].detach().float().requires_grad_(requires_grad)
        comp_kv = inputs["compressed_kv"].detach().float().requires_grad_(requires_grad)
        sink = inputs["sink"].detach().float().requires_grad_(requires_grad)
        out = compressed_attention_torch(
            q,
            local_kv,
            comp_kv,
            sink,
            window=inputs["window"],
            ratio=inputs["ratio"],
            indices=inputs["indices"],
            scale=inputs["scale"],
        )
        if output_grad is None:
            return {"out": out}
        out.backward(output_grad.float())
        return {
            "out": out.detach(),
            "q": q.grad,
            "local_kv": local_kv.grad,
            "compressed_kv": comp_kv.grad,
            "sink": sink.grad,
        }

    def errors(self, actual: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, float]:
        return {name: relative_l2(actual[name], value) for name, value in reference.items()}


if __name__ == "__main__":
    run_from_command_line(
        "Benchmarks sparse attention kernels.",
        [IndexedAttentionBenchmark(), CompressedAttentionBenchmark()],
    )
