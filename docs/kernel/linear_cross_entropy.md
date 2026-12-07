# Linear Cross-Entropy

## About

`d9d_kernel.linear_cross_entropy` computes the per-token cross-entropy of `hidden_states @ weight.T` without materializing the logits. The [causal language modeling head](../nn/head.md#causal-language-modelling) of d9d uses it. With `temperature`, the negated loss is the log-probability of the target at that temperature, e.g. of a token sampled in reinforcement learning.

## How It Works

*   **Forward**: The pass computes the logits tile by tile and keeps their log-sum-exp per token. With skipping and a gradient to compute, it also keeps the softmax mass of each tile.
*   **Backward**: The pass recomputes the logits in chunks of the vocabulary. It holds the logit gradients of one chunk, at most `max_buffer_bytes` (256 MiB by default).
*   **Determinism**: No kernel uses atomics, so two runs give the same gradients bit for bit.
*   **Split backward**: In a [split backward pass](../autograd/split_backward.md), the backward pass computes only the gradients of the enabled direction. Each direction recomputes the logits, so the two passes together do four matmuls instead of three.

### Skipping Light Logits

With a large vocabulary and a trained model, most of the softmax mass lies in a few logits. With a positive `grad_threshold`, the backward pass skips tiles of logits with little mass. The gradient mass of a token is `|grad_loss| * (1 - p_target)`. For each token, the L1 norm of the dropped softmax gradient stays below `grad_threshold` times the largest gradient mass of the call. The logits of the targets are never skipped. On the four Qwen models of the benchmarks below, `grad_threshold=2**-5` skips about 70% to 80% of the tiles.

The bound is the same for all tokens, so it trades the accuracy of single tokens for speed:

*   **Small gradients**: A token with a small gradient can lose a large share of it. Such tokens are confident ones, or tokens with a small advantage in reinforcement learning. On 4096 tokens of Qwen3-1.7B with `grad_threshold=2**-5`, about 1% of the tokens lose more than half of the gradient of their hidden states. This holds both with a mean loss and with a random advantage per sequence of 512 tokens. The filter of Cut Cross-Entropy loses as much on these tokens.
*   **Batch dependence**: The bound depends on the other tokens of the call, so the gradients change with the microbatch size and the data-parallel size.
*   **Flat softmax**: A freshly initialized model spreads the mass over all tiles, so the pass skips few of them.

With `grad_threshold=0`, the default, the gradients are exact.

### Limits

*   The kernels need a GPU supported by Triton. bf16 inputs need an Ampere GPU or newer. The launch settings are tuned on an RTX 3090.
*   The kernels do not support a vocabulary sharded with tensor parallelism.
*   The loss is per token. Reduce it yourself, e.g. with a mean over the tokens that are not ignored.
*   With fp16 inputs, the logit gradients of one chunk are stored in fp16. They lose precision with small loss gradients, e.g. of a mean over many tokens. Use bf16.
*   The forward pass needs `n_tokens * vocab_size / 16` bytes of workspace, and twice that with skipping. For 16384 tokens and a vocabulary of 248320, that is about 240 MiB.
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

# Skipping light logits is faster, and the gradients are approximate.
loss = linear_cross_entropy(hidden_states, weight, targets, grad_threshold=2**-5)
```

## Benchmarks (bf16, RTX 3090)

The inputs come from each model on the first 16384 tokens of the d9d documentation. They are its final hidden states, its output projection and the next tokens. Random inputs would put the softmax mass in the wrong logits and change what each kernel can skip. Every token gets the loss gradient `1 / n_tokens`, as from a mean loss. [Liger Kernel](https://github.com/linkedin/Liger-Kernel) returns only the mean loss, which gives the same gradients.

*   **Throughput**: The FLOPs of the unfused matmuls, `2 * n_tokens * hidden_size * vocab_size` for the forward pass and three times that for both passes. A pass that skips tiles can exceed the peak of the GPU.
*   **Memory**: The peak memory of one call above the memory of its inputs. It includes the gradients of the inputs.
*   **Errors**: The relative L2 error of the gradients against an fp32 reference. Rounding the gradients to bf16 alone gives about 2e-3.

Missing points ran out of memory.

### Exact Gradients

The implementations compute every logit. Results of the forward and backward passes:

*   **Speed**: This kernel is up to 23% faster than [Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy) without its filter. It is 27% to 38% slower than `torch.compile()`, which stores the logits instead of recomputing them.
*   **Errors**: The gradient errors stay between 1.7e-3 and 2.2e-3, close to the bf16 rounding. The other implementations have 2.5 to 11 times larger errors.
*   **Loss**: Cut Cross-Entropy rounds the logits to bf16 before the softmax. On 4096 tokens of Qwen3-1.7B, its loss of a single token is off by 0.02 nats on average and 0.12 nats at most. The loss of this kernel is off by 1.1e-5 and 1.4e-4 nats.
*   **Memory**: This kernel takes 260 to 420 MiB more than Cut Cross-Entropy. The difference is the chunk buffer and an fp32 accumulator of the gradient of the hidden states. At 16384 tokens, it takes 4 to 8 times less than `torch.compile()`.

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

Two implementations skip logits with little softmax mass in the backward pass. This kernel does so with `grad_threshold=2**-5`, and Cut Cross-Entropy with its default filter. Their forward passes take the time of the exact ones above. The errors of single tokens are in [Skipping Light Logits](#skipping-light-logits). Results of the forward and backward passes:

*   **Speed**: This kernel is 1.5 to 2.1 times as fast as its exact pass. On Qwen3-1.7B and the larger models, it is 6% to 31% faster than Cut Cross-Entropy. On Qwen3-0.6B, it ranges from 3% slower to 7% faster.
*   **Errors**: The gradient errors stay between 2.0e-3 and 3.4e-3. Cut Cross-Entropy has 4 to 7 times larger errors.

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
