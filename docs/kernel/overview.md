# Kernels Overview

## About

The `d9d-kernel` package (`import d9d_kernel`) holds the GPU kernels of d9d, written in [Triton](https://github.com/triton-lang/triton). It depends only on PyTorch and Triton, so you can call the kernels without d9d:

```bash
pip install d9d-kernel
```

d9d layers, e.g. `RMSNorm`, call these kernels.

## Kernels

*   **[Attention Merge](./attention_merge.md)**: The merge of attention results by their log-sum-exp and the gradient of an attention sink.
*   **[RMSNorm](./rms_norm.md)**: Fused forward and backward passes of RMS normalization.
