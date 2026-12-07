# Attention Merge

## About

`d9d_kernel.attention_merge` merges attention results over disjoint keys of the same queries into one softmax, by their log-sum-exp, and computes the gradient of an attention sink. [`merge_sdpa_outputs()` and `sdpa_sink_gradient()`](../nn/attention.md) of `d9d.nn` call it.

## How It Works

*   **Merge**: `merge_attention()` merges two results, or one result and a sink, in one pass over the outputs. A query that sees no key in a result has a log-sum-exp of `-inf` there and gets no weight from it.
*   **Sink gradient**: `attention_sink_gradient()` reads the merged output and its gradient once and sums the gradient of the sink per query.

The kernels need a GPU supported by Triton.

## Usage

```python
import torch

from d9d_kernel.attention_merge import merge_attention

out_a = torch.randn(4096, 32, 128, device="cuda", dtype=torch.bfloat16)
out_b = torch.randn_like(out_a)
lse_a = torch.randn(32, 4096, device="cuda")
lse_b = torch.randn_like(lse_a)

out, lse = merge_attention(out_a, lse_a, out_b, lse_b, sink=None, dtype=torch.bfloat16)
```

## Benchmarks (bf16, RTX 3090)

The merge reads two outputs and writes one, and the sink gradient reads an output and its gradient. Both have 32 heads.

=== "D = 64"

    ```benchmark
    {"data": "attention_merge/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 64}}
    ```

    ```benchmark
    {"data": "attention_sink_gradient/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 64}}
    ```

=== "D = 128"

    ```benchmark
    {"data": "attention_merge/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 128}}
    ```

    ```benchmark
    {"data": "attention_sink_gradient/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 128}}
    ```

=== "D = 192"

    ```benchmark
    {"data": "attention_merge/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 192}}
    ```

    ```benchmark
    {"data": "attention_sink_gradient/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 192}}
    ```

=== "D = 256"

    ```benchmark
    {"data": "attention_merge/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 256}}
    ```

    ```benchmark
    {"data": "attention_sink_gradient/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"head_dim": 256}}
    ```

## API Reference

::: d9d_kernel.attention_merge
