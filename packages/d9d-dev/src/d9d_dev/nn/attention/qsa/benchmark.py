"""Measure a full BF16 GQA training layer with index selection, sparse KL and backward on one CUDA GPU."""

import argparse
import csv
import os
import statistics
import sys

import torch
from d9d.nn.attention import MultiHeadLatentSparseAttention
from d9d.nn.attention import GroupedQuerySparseAttention, QwenSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=["qsa","dsa","mla"], default="qsa")
    parser.add_argument("--seq", type=int, default=262144)
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault("D9D_BACKEND_AUTO_SDPA", '{"kind":"torch"}')
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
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
        QwenSparseAttention(**common, token_budget=args.budget)
        if args.layer == "qsa"
        else GroupedQuerySparseAttention(**common, index_top_k=args.budget, index_n_heads=8, index_head_dim=64)
    )
    hidden = 4096
    if args.layer == "mla":
        hidden = 2048
        layer = MultiHeadLatentSparseAttention(hidden,16,128,64,128,512,None,1e-6,8,64,args.budget,RotaryEmbeddingStyle.HALF)
    layer = layer.to(device, dtype)
    layer.reset_parameters()
    x = torch.randn(1, args.seq, hidden, device=device, dtype=dtype, requires_grad=True)
    cos, sin = prepare_rotary_cos_sin_emb(10000, 64, args.seq, device, dtype, RotaryEmbeddingStyle.HALF)
    rope = (cos.unsqueeze(0), sin.unsqueeze(0))
    times = []
    writer = csv.writer(sys.stdout)
    writer.writerow([torch.cuda.get_device_name(), args.layer, args.seq, args.budget])
    for rep in range(-1, args.reps):
        layer.zero_grad(set_to_none=True)
        x.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        y, kl = layer(x, rope, return_indexer_loss=True)
        loss = y.mean(dtype=torch.float32) + kl
        b.record()
        loss.backward()
        c.record()
        c.synchronize()
        row = (a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c), torch.cuda.max_memory_allocated() / 2**30)
        if rep >= 0:
            times.append(row)
        writer.writerow([rep, *row])
        sys.stdout.flush()
        if not torch.isfinite(loss) or any(
            p.grad is None or not p.grad.flatten()[:: max(1, p.numel() // 4096)].isfinite().all()
            for p in (x, *layer.parameters())
        ):
            raise RuntimeError("Missing or non-finite sampled gradient or loss")
        del y, loss, kl
    writer.writerow(
        ["median forward_ms backward_ms step_ms peak_GiB", *(statistics.median(c) for c in zip(*times, strict=True))]
    )


if __name__ == "__main__":
    main()
