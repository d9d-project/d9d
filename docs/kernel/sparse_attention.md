# Sparse Attention

## About

`d9d_kernel.sparse_attention` provides fused Triton GPU kernels for sparse attention and sparse index scoring:

*   `indexed_attention`: scaled dot-product attention over per-query selected key indices (shared across KV heads or per KV head).
*   `selected_dots`: per-head query-key dot products at selected indices in fp32, used for indexer distillation losses.
*   `compressed_attention`: shared-KV attention over a local sliding window, compressed summaries and a learned attention sink.
*   `lightning_index_scores`, `block_relu_scores`, `block_max_scores`: pure-forward fp32 index scoring kernels for causal token, microblock and closed-block selection.

## How It Works

*   **Online softmax over gathered keys**: `indexed_attention` and `compressed_attention` stream over tiles of selected keys in fp32 without materializing `(seq_len, seq_len)` score matrices or concatenating local and compressed KV tensors.
*   **Split head dimensions**: `indexed_attention` and `selected_dots` split non-power-of-two head dimensions above 256 (such as 576 in absorbed MLA) into two power-of-two tiles so register usage stays bounded without padding to 1024.
*   **Autograd and split backward**: The backward passes of `indexed_attention`, `selected_dots` and `compressed_attention` scatter key/value gradients into fp32 buffers with relaxed atomic adds. `indexed_attention` computes query, key and value gradients only in the input phase. `compressed_attention` checks [`d9d-autograd`](../autograd/split_backward.md) directions to separate activation gradients from the `sink` weight gradient.
*   **bf16 precision**: When queries or keys need gradients, `indexed_attention` saves the rounding residual of the output. This costs two bytes per output element and reduces gradient error when one key dominates.

## Limits

*   All kernels require CUDA tensors in `float16`, `bfloat16` or `float32`.
*   Backward passes that accumulate scattered key/value gradients use atomic additions, so they are non-deterministic and raise `RuntimeError` when `torch.are_deterministic_algorithms_enabled()` is `True`.
*   Maximum supported head dimensions are 768 for `indexed_attention` and `selected_dots` (512 for value head dimension), 512 for `compressed_attention`, and 256 for the index scoring kernels (with at most 128 indexer heads and block size at most 256).

## Usage

```python
import torch

from d9d_kernel.sparse_attention import indexed_attention, lightning_index_scores, selected_dots

q = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, 1024, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(1, 1024, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

iq = torch.randn(1, 1024, 4, 64, device="cuda", dtype=torch.bfloat16)
ik = torch.randn(1, 1024, 64, device="cuda", dtype=torch.bfloat16)
iw = torch.ones(1, 1024, 4, device="cuda", dtype=torch.bfloat16)

scores = lightning_index_scores(iq, ik, iw)
indices = scores.topk(128, dim=-1).indices.to(torch.int32)

out = indexed_attention(q, k, v, indices)
dots = selected_dots(q.detach(), k.detach(), indices)
```

## API Reference

::: d9d_kernel.sparse_attention
