# Sparse Attention Kernels

## About

The sparse attention kernels score or attend to selected tokens, four-token blocks, MiniMax index blocks and compressed summaries. The benchmarks take projected tensors as input. Query throughput counts one query position across all its heads.

## Benchmarks (bf16, H100)

The runner compares each operation with PyTorch and checks its output and, for differentiable operations, its input gradients against an fp32 reference. The horizontal axis is sequence length. Run the suite from the repository root.

```bash
uv run python -m d9d_kernel_dev.sparse_attention.benchmark docs/kernel/benchmark
```

=== "Indexed attention"

    Eight query heads attend to two KV heads of width 128. Each query selects up to 2,048 distinct causal tokens sampled uniformly without replacement. Both providers use the same indices. The PyTorch baseline computes dense scores before gathering the selected positions.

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
