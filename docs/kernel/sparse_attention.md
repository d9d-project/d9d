# Sparse Attention Kernels

## About

The sparse attention kernels score or attend to selected tokens, four-token blocks, MiniMax index blocks and compressed summaries. The [sparse attention layers](../nn/attention.md#calling-a-sparse-attention-layer) of `d9d.nn` call them. This page is for readers who extend the kernels.

## How It Works

*   **Indexed attention**: `d9d_kernel.dsa` computes attention over the selected key rows of each query. `indexed_attention()` takes the selected indices directly. `IndexedKeys.attend()` also chooses between the indexed kernels, fused dense SDPA and PyTorch.
*   **Qwen block scores**: `d9d_kernel.qsa.block_scores()` scores completed four-token blocks for a chunk of queries.
*   **MiniMax routing**: `d9d_kernel.msa.select_blocks()` selects blocks independently for each KV group and reserves one slot for the current block.
*   **Compressed attention**: `d9d_kernel.compressed` attends to local tokens and to summaries, selects summaries for CSA and computes the indexer KL over the selected summaries.

### Indexed Attention

Hopper groups query heads that share a KV head for bf16 training. Backward in fp16 uses fp32 score gradients. On B200 and B300, aligned K/V rows can use Blackwell TMA gather. Other layouts and CUDA architectures use strided loads.

Triton times a small set of tile sizes and warp counts on first use. Backward also tries interleaving query positions to reduce contention when they update the same key and value gradients. Later calls reuse the chosen configuration. CUDA graph capture uses a previously measured configuration when available and a fixed launch otherwise.

For H100 training with 128- or 192-wide Q/K heads and no external mask, the default can use fused masked SDPA. It does so when the selection covers at least a quarter of the sequence, the sequence is a multiple of eight, and the square mask has at most 2²⁶ entries. When top-k covers the longest segment in a packed row, the layer uses segment-local causal indices directly.

### Indexer and KL

The DSA indexer keeps projected queries, keys and gates in the training dtype. It accumulates logits and reduces heads in fp32, scoring each causal query chunk only against its reachable key prefix.

For long bf16 sequences on Hopper with one batch row and no attention bias, the selected KL can accumulate the indexer gradients in fp32 as it processes each query chunk. The 32-query-head, 8-KV-head GQA layer can reuse the attention scores for its teacher. Other supported CUDA shapes retain one score derivative per selected key within the memory budget. They recompute the teacher during backward when the selection exceeds it.

With pooled index keys, the long-context bf16 path on Hopper groups queries by their selected block, so that one tile of projected teacher keys serves multiple queries.

### Absorbed MLA

On H100, the bf16 kernel for 16 heads, a 512-channel KV latent and 64 RoPE channels reads the latent once per selected key tile. Its backward adds the key and value contributions to the latent gradient in fp32 before writing it. With four-token blocks and a budget of 2048 tokens, backward groups these updates by key range and reduces the query gradients in a separate pass. This schedule applies to a single batch row of 65536 to 262144 tokens, including packed documents.

### Compressed Attention

The CSA student accumulates gradients for shared keys in fp32. Its fused backward reuses the gradient of each selected score. Longer segments recompute those gradients to bound the saved activations.

## Limits

*   **Hardware**: The indexed kernels need an NVIDIA GPU of compute capability 8.0 or above. `IndexedKeys.attend()` uses PyTorch on other devices.
*   **Dtypes**: `indexed_attention()` takes fp16 or bf16 queries, keys and values and int32 or int64 indices on one CUDA device. `IndexedKeys.attend()` uses PyTorch for other dtypes.
*   **Indices**: The indices of each query must be unique and padded with `-1`.
*   **Bias**: `indexed_attention()` takes only a constant bias. `IndexedKeys.attend()` uses PyTorch for a bias that requires a gradient, and for deterministic algorithms.

## Usage

```python
import torch

from d9d_kernel.dsa import indexed_attention

seq_len, top_k = 4096, 2048
q = torch.randn(1, seq_len, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(1, seq_len, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

# Each query selects the last top_k keys up to itself.
positions = torch.arange(seq_len, device="cuda")
indices = positions[:, None] - torch.arange(top_k, device="cuda")
indices = indices.masked_fill(indices < 0, -1)[None].int()

out = indexed_attention(q, k, v, indices, bias=None, scale=128**-0.5)
out.sum().backward()
```

## Benchmarks (bf16, H100)

The benchmarks take projected tensors as input. Query throughput counts one query position across all its heads. The horizontal axis is sequence length. The runner compares each operation with PyTorch and checks its output and, for differentiable operations, its input gradients against an fp32 reference. Run the suite from the repository root.

```bash
uv run python -m d9d_kernel_dev.sparse_attention.benchmark docs/kernel/benchmark
```

=== "Indexed attention"

    Eight query heads attend to two KV heads of width 128. Each query selects up to 2048 distinct causal tokens sampled uniformly without replacement. Both providers use the same indices. The PyTorch baseline computes dense scores before gathering the selected positions.

    ```benchmark
    {"data":"indexed_sparse_attention/nvidia-h100-80gb-hbm3.json","mode":"forward_backward","config":{"top_k":2048}}
    ```

=== "QSA block scores"

    Four index heads score completed four-token blocks.

    ```benchmark
    {"data":"qsa_block_scores/nvidia-h100-80gb-hbm3.json","mode":"forward","config":{"block_size":4}}
    ```

=== "MiniMax index scores"

    One index head scores the three most recent closed blocks and the current block, each up to 128 tokens wide. The PyTorch baseline computes dense scores before gathering the selected blocks.

    ```benchmark
    {"data":"msa_index_scores/nvidia-h100-80gb-hbm3.json","mode":"forward_backward","config":{"block_size":128,"blocks":4}}
    ```

=== "MiniMax routing"

    Two KV groups each select up to three historical blocks and the current block.

    ```benchmark
    {"data":"msa_block_selection/nvidia-h100-80gb-hbm3.json","mode":"forward","config":{"block":128,"count":4}}
    ```

=== "Compressed attention"

    Eight heads attend to a local window of 128 tokens. With four-token compression they also read up to 64 of the most recent completed summaries. With 128-token compression they read every completed summary. The PyTorch baseline computes dense local and summary scores before masking.

    ```benchmark
    {"data":"compressed_sparse_attention/nvidia-h100-80gb-hbm3.json","mode":"forward_backward","config":{"ratio":4,"window":128}}
    ```

    ```benchmark
    {"data":"compressed_sparse_attention/nvidia-h100-80gb-hbm3.json","mode":"forward_backward","config":{"ratio":128,"window":128}}
    ```

## API Reference

::: d9d_kernel.dsa

::: d9d_kernel.qsa

::: d9d_kernel.msa

::: d9d_kernel.compressed
