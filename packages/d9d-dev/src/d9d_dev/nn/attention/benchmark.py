"""Measures a full bf16 sparse-attention layer, including routing, indexer KL and backward, on one CUDA GPU."""

import argparse
import os
import sys

import torch
from d9d.nn.attention import (
    CompressedSparseAttention,
    GroupedQuerySparseAttention,
    MiniMaxSparseAttention,
    MultiHeadLatentSparseAttention,
    QwenSparseAttention,
)
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel_dev.benchmark import measure


def build_layer(name: str, budget: int):
    if name == "mla":
        return MultiHeadLatentSparseAttention(
            2048, 16, 128, 64, 128, 512, None, 1e-6, 8, 64, budget, RotaryEmbeddingStyle.HALF
        ), 2048
    if name == "msa":
        if budget < 128 or budget % 128:
            raise ValueError("MiniMax requires whole 128-token blocks.")
        return MiniMaxSparseAttention(
            1024, 8, 2, 128, RotaryEmbeddingStyle.HALF, block_size=128, num_blocks=budget // 128, rope_dim=64
        ), 1024
    if name in {"csa", "hca"}:
        if name == "csa" and (budget < 4 or budget % 4):
            raise ValueError("CSA requires whole four-token summaries.")
        return CompressedSparseAttention(
            1024,
            16,
            512,
            256,
            2,
            128,
            compress_ratio=4 if name == "csa" else 128,
            index_n_heads=8,
            index_head_dim=128,
            index_top_k=budget // 4,
        ), 1024
    common = {
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rope_dim": 64,
        "rope_style": RotaryEmbeddingStyle.HALF,
        "qk_norm_eps": None,
        "enable_output_gate": True,
    }
    layer = (
        QwenSparseAttention(**common, token_budget=budget)
        if name == "qsa"
        else GroupedQuerySparseAttention(**common, index_top_k=budget, index_n_heads=8, index_head_dim=64)
    )
    return layer, 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=["dsa", "mla", "qsa", "msa", "csa", "hca"], default="dsa")
    parser.add_argument("--seq", type=int, default=262144)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    os.environ.setdefault("D9D_BACKEND_AUTO_SDPA", '{"kind":"torch"}')
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    layer, hidden = build_layer(args.layer, args.budget)
    layer = layer.to(device, dtype)
    layer.reset_parameters()
    x = torch.randn(1, args.seq, hidden, device=device, dtype=dtype, requires_grad=True)
    if args.layer in {"msa", "csa", "hca"}:
        angles = torch.randn(1, args.seq, 32, device=device, dtype=dtype).repeat(1, 1, 2)
        rope = angles.cos(), angles.sin()
    else:
        cos, sin = prepare_rotary_cos_sin_emb(10000, 64, args.seq, device, dtype, RotaryEmbeddingStyle.HALF)
        rope = cos.unsqueeze(0), sin.unsqueeze(0)

    def setup():
        layer.zero_grad(set_to_none=True)
        x.grad = None

    def step():
        output, kl = layer(x, rope, return_indexer_loss=True)
        (output.mean(dtype=torch.float32) + kl).backward()

    timing = measure(step, setup, min_repeats=args.reps)
    sys.stdout.write(f"{timing}\n")


if __name__ == "__main__":
    main()
