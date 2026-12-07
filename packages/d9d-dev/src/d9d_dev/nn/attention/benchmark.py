"""Measures a full bf16 sparse-attention layer, including routing, indexer KL and backward, on one CUDA GPU."""

import argparse
import os
import sys

import torch
from d9d.nn.attention import (
    GroupedQuerySparseAttention,
    MultiHeadLatentSparseAttention,
    QwenSparseAttention,
)
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel_dev.benchmark import measure


def build_layer(name: str, budget: int, index_kpool: int):
    if name == "mla":
        return MultiHeadLatentSparseAttention(
            2048,
            16,
            128,
            64,
            128,
            512,
            None,
            1e-6,
            8,
            64,
            budget,
            RotaryEmbeddingStyle.HALF,
            index_kpool=index_kpool,
        ), 2048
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
    parser.add_argument("--layer", choices=["dsa", "mla", "qsa"], default="dsa")
    parser.add_argument("--seq", type=int, default=262144)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--index-kpool", type=int, choices=[1, 4], default=1, help="MLA index pooling factor")
    args = parser.parse_args()
    if args.index_kpool != 1 and args.layer != "mla":
        parser.error("--index-kpool requires --layer mla")
    os.environ.setdefault("D9D_BACKEND_AUTO_SDPA", '{"kind":"torch"}')
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    layer, hidden = build_layer(args.layer, args.budget, args.index_kpool)
    layer = layer.to(device, dtype)
    layer.reset_parameters()
    x = torch.randn(1, args.seq, hidden, device=device, dtype=dtype, requires_grad=True)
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
