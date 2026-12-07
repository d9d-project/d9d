# Normalization Layers

## About

The `d9d.nn.normalization` package implements normalization layers.

## RMSNorm

`RMSNorm` implements [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).

It calls the fused GPU kernels of [`d9d_kernel.rms_norm`](../kernel/rms_norm.md), so it requires a GPU supported by Triton.

It supports zero-centered scaling weights (`zero_centered=True`). They are initialized to 0, and the kernel scales by `weight + 1`.

## Usage

```python
import torch

from d9d.nn.normalization import RMSNorm

norm = RMSNorm(hidden_size=2048, eps=1e-6).cuda()
norm.reset_parameters()

hidden_states = torch.randn(2, 16, 2048, device="cuda")
output = norm(hidden_states)  # (2, 16, 2048)
```

## API Reference

::: d9d.nn.normalization
