# Kernels Overview

## About

The `d9d-kernel` package (`import d9d_kernel`) holds the GPU kernels of d9d, written in [Triton](https://github.com/triton-lang/triton). It depends on PyTorch, Triton and [`d9d-autograd`](../autograd/split_backward.md), so you can call the kernels without d9d:

```bash
pip install d9d-kernel
```

d9d layers, e.g. `RMSNorm`, `MoELayer` and the causal language modeling head, call these kernels.

## Kernels

*   **[Attention Merge](./attention_merge.md)**: The merge of attention results by their log-sum-exp and the gradient of an attention sink.
*   **[Linear Cross-Entropy](./linear_cross_entropy.md)**: The per-token cross-entropy of a linear projection without materialized logits.
*   **[MoE Permutation](./moe_permute.md)**: Moving the tokens of a Mixture-of-Experts layer to their experts and back.
*   **[RMSNorm](./rms_norm.md)**: Fused forward and backward passes of RMS normalization.
