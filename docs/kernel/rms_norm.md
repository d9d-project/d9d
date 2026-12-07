# RMSNorm

## About

`d9d_kernel.rms_norm` computes [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) over the last dimension, with fused GPU kernels for the forward and backward passes. [`RMSNorm`](../nn/normalization.md) of `d9d.nn` calls it.

## How It Works

*   **Forward**: One program normalizes one or more whole rows. It computes in fp32 whatever the input dtype, and it saves the inverse RMS of each row for the backward pass.
*   **Backward**: One kernel computes the input gradient and the weight gradient in one pass over the rows. It reuses the saved inverse RMS. Each program sums the weight gradient of its rows in fp32 and adds the sum to the result with an atomic add.

The kernels need a GPU supported by Triton. The atomic adds run in a different order on each call, so the weight gradient can differ in the last bits between runs.

## Usage

```python
import torch

from d9d_kernel.rms_norm import rms_norm

x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
weight = torch.ones(4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)

out = rms_norm(x, weight, eps=1e-6)
out.sum().backward()
```

## Benchmarks (bf16, RTX 3090)

The throughput counts the input and the output in the forward pass, and the input, the output gradient and the input gradient in the backward pass.

=== "H = 128"

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 128}}
    ```

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 128}}
    ```

=== "H = 256"

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 256}}
    ```

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 256}}
    ```

=== "H = 1024"

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 1024}}
    ```

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 1024}}
    ```

=== "H = 4096"

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 4096}}
    ```

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 4096}}
    ```

=== "H = 7168"

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 7168}}
    ```

    ```benchmark
    {"data": "rms_norm/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 7168}}
    ```

## API Reference

::: d9d_kernel.rms_norm
