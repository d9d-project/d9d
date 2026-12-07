# Linear Cross-Entropy

## About

`d9d_kernel.linear_cross_entropy` computes the per-token cross-entropy of `hidden_states @ weight.T / temperature` without materializing the logits. The [causal language modeling head](../nn/head.md#causal-language-modelling) uses it. The negated loss is the log-probability of the target, e.g. of a token sampled in reinforcement learning.

## How It Works

*   **Backward**: The pass recomputes the logits in chunks of the vocabulary, at most `max_buffer_bytes` per chunk. No kernel uses atomics, so the gradients are deterministic.
*   **Split backward**: In a [split backward pass](../autograd/split_backward.md), each direction recomputes the logits and computes only its own gradient.

### Skipping Light Logits

With a positive `grad_threshold`, the backward pass skips tiles of logits with little softmax mass. Each token may lose up to `grad_threshold` times the largest `|grad_loss| * (1 - p_target)` of the call. So tokens with small gradients can lose a large share of theirs. The logits of the targets are never skipped. With `grad_threshold=0`, the default of `linear_cross_entropy()`, the gradients are exact. The causal language modeling head uses `2**-5`.

### Limits

*   bf16 inputs need an Ampere GPU or newer. Prefer bf16 over fp16, which loses precision on small loss gradients.
*   The vocabulary cannot be sharded with tensor parallelism.
*   The forward pass needs `n_tokens * vocab_size / 16` bytes of workspace, twice that with skipping.
*   A target outside the vocabulary gets a NaN loss and no gradient.

## Usage

```python
import torch

from d9d_kernel.linear_cross_entropy import linear_cross_entropy

hidden_states = torch.randn(4, 2048, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
weight = torch.randn(151936, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
targets = torch.randint(0, 151936, (4, 2048), device="cuda")

loss = linear_cross_entropy(hidden_states, weight, targets)
loss.mean().backward()
```

## Benchmarks (bf16, RTX 3090)

The inputs are the hidden states, the output projection and the next tokens of each model on the d9d documentation. Throughput counts the FLOPs of the unfused matmuls, so skipping can exceed the peak of the GPU. Errors are relative to an fp32 reference. Missing points ran out of memory.

### Exact Gradients

=== "Qwen3-0.6B"

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}, "metric": "memory"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 1024, "vocab_size": 151936}}
    ```

=== "Qwen3-1.7B"

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}, "metric": "memory"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "vocab_size": 151936}}
    ```

=== "Qwen3-4B"

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}, "metric": "memory"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2560, "vocab_size": 151936}}
    ```

=== "Qwen3.5-2B"

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}, "metric": "memory"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}, "metric": "error", "error": "weight"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "vocab_size": 248320}}
    ```

### With Skipping

The charts compare this kernel with `grad_threshold=2**-5` and Cut Cross-Entropy with its default filter.

=== "Qwen3-0.6B"

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 1024, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

=== "Qwen3-1.7B"

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

=== "Qwen3-4B"

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2560, "vocab_size": 151936}, "metric": "error", "error": "weight"}
    ```

=== "Qwen3.5-2B"

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}, "metric": "error", "error": "hidden_states"}
    ```

    ```benchmark
    {"data": "linear_cross_entropy_skipping/nvidia-geforce-rtx-3090.json", "mode": "forward_backward", "config": {"hidden_size": 2048, "vocab_size": 248320}, "metric": "error", "error": "weight"}
    ```

## API Reference

::: d9d_kernel.linear_cross_entropy
