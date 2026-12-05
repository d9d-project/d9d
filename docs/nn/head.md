# Model Heads

## About

The `d9d.nn.head` package provides task heads. A task head turns backbone hidden states into a typed output. Each head takes the hidden states and its own shared input, such as labels or a pooling mask.

## Heads

### Causal Language Modelling

`SplitLanguageModellingHead` computes the per-token cross-entropy loss for causal language modeling. Labels equal to `LM_IGNORE_INDEX` are ignored.

The vocabulary can consist of several independent splits, like in [`SplitTokenEmbeddings`](./embedding.md).

The head computes the loss with `d9d.kernel.linear_cross_entropy`, a set of Triton kernels that never materialize the full logits tensor:

*   **Forward**: A matmul computes the logits in fp32 tiles and reduces each tile to a partial log-sum-exp in its epilogue. A second kernel merges the partial results in a fixed order.
*   **Backward**: The pass recomputes the logits in chunks of the vocabulary. It stores the softmax gradients of one chunk, then computes the gradients of the hidden states and of the weight with two matmuls. It subtracts the target from its softmax probability in fp32 before it rounds the gradient to the input dtype, so confident tokens keep their small gradient. The matmuls accumulate in fp32. No kernel uses atomics, so the gradients are deterministic.

With a large vocabulary and a trained model, most of the softmax mass lies in a few logits. The backward pass skips the tiles of 32 x 32 logits that carry little mass. For each token, it skips the lightest tiles as long as the L1 norm of the skipped softmax gradient stays below `grad_threshold` times the largest gradient mass of a token, `max(|grad_loss| * (1 - p_target))`. It keeps the tiles of the targets. The forward pass records the mass of each tile, so the backward pass finds these tiles before it computes them, and it neither recomputes nor multiplies them.

On the benchmark below, the default `grad_threshold=2**-5` skips 73% of the tiles. A flat softmax, as in a freshly initialized model, spreads the mass over all tiles, so the pass skips few of them and the gradients stay close to exact. With `grad_threshold=0`, the gradients are exact, and the pass skips only the tiles of tokens with `LM_IGNORE_INDEX`.

The kernels need a GPU supported by Triton. bf16 inputs need an Ampere GPU or newer. The kernels are tuned on Ampere. They do not support a vocabulary sharded with tensor parallelism.

### Linear Cross-Entropy on a Trained Model (bf16, RTX 3090)

The hidden states come from Qwen3-1.7B on 8192 tokens of text: hidden size 2048, vocabulary of 151936. The time covers the forward and backward passes. The errors are relative to an fp32 reference.

| Implementation                                           | Time, ms | Extra memory, MiB | Loss error | Hidden gradient error | Weight gradient error |
|:---------------------------------------------------------|---------:|------------------:|-----------:|----------------------:|----------------------:|
| `linear_cross_entropy`, `grad_threshold=2**-3`           |      130 |               342 |     1.8e-5 |                5.7e-3 |                4.5e-3 |
| `linear_cross_entropy`, `grad_threshold=2**-5`           |      178 |               342 |     1.8e-5 |                2.7e-3 |                2.1e-3 |
| `linear_cross_entropy`, `grad_threshold=0`               |      300 |               320 |     1.8e-5 |                2.1e-3 |                1.9e-3 |
| [Cut Cross-Entropy](https://github.com/apple/ml-cross-entropy) 25.9.3, default filter |      208 |                 1 |     6.5e-3 |                1.2e-2 |                1.0e-2 |
| Cut Cross-Entropy 25.9.3, no filter                      |      362 |                 0 |     6.5e-3 |                1.7e-2 |                1.0e-2 |
| bf16 logits with `F.cross_entropy`                       |      277 |             13619 |     6.5e-3 |                1.1e-2 |                5.6e-3 |
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) 0.7.0 `LigerFusedLinearCrossEntropyFunction` |      605 |              1818 |          - |                     - |                     - |

Liger Kernel supports only a scalar loss, so its errors are not comparable.

### Linear Cross-Entropy Kernel Benchmarks (bf16, RTX 3090)

The inputs are synthetic logits with a Zipf prior over the vocabulary, tuned to match Qwen3-1.7B: `grad_threshold=2**-5` keeps 30% of the tiles, and the median `p_target` is 0.25. The throughput counts the FLOPs of the unfused matmuls, `2 * n_tokens * hidden_size * vocab_size` in the forward pass and three times that for the forward and backward passes, so a pass that skips tiles can exceed the peak of the GPU. Missing points ran out of memory.

The filter of Cut Cross-Entropy skips more on these logits than on Qwen3-1.7B, so compare its speed and errors with the table above. The exact pass recomputes the logits, so it does a third more matmuls than `torch.compile()`, which stores them. It uses less memory instead: with 16384 tokens, hidden size 4096 and a vocabulary of 151936, the forward and backward passes take 1.8 GiB, including the gradients of 1.25 GiB. `torch.compile()` takes 5.9 GiB and Liger Kernel 4.9 GiB.

**Forward and Backward, Hidden Size = 1024, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D1024_V151936.png)

**Forward and Backward, Hidden Size = 2048, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D2048_V151936.png)

**Forward and Backward, Hidden Size = 4096, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D4096_V151936.png)

**Forward and Backward, Hidden Size = 7168, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D7168_V151936.png)

**Forward and Backward, Hidden Size = 4096, Vocabulary Size = 32000**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D4096_V32000.png)

**Forward and Backward, Hidden Size = 4096, Vocabulary Size = 262144**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_backward_D4096_V262144.png)

**Forward, Hidden Size = 1024, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D1024_V151936.png)

**Forward, Hidden Size = 2048, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D2048_V151936.png)

**Forward, Hidden Size = 4096, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D4096_V151936.png)

**Forward, Hidden Size = 7168, Vocabulary Size = 151936**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D7168_V151936.png)

**Forward, Hidden Size = 4096, Vocabulary Size = 32000**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D4096_V32000.png)

**Forward, Hidden Size = 4096, Vocabulary Size = 262144**

![](./benchmark/linear_cross_entropy/linear_cross_entropy_forward_D4096_V262144.png)

### Classification

`ClassificationHead` applies dropout and a linear projection, and returns fp32 logits.

### Embedding

`EmbeddingHead` returns fp32 embeddings, with an optional linear projection and L2 normalization.

Both `ClassificationHead` and `EmbeddingHead` take an optional `pooling_mask` that selects the tokens to use. You can build it with `d9d.data.token_pooling_mask_from_attention_mask`.

## Usage

```python
import torch

from d9d.nn.head import LM_IGNORE_INDEX, SequenceCausalLMHeadShared, SplitLanguageModellingHead

head = SplitLanguageModellingHead(
    split_vocab_size={"orig": 151936, "special": 8},
    split_order=["orig", "special"],
    hidden_size=2048,
).to(device="cuda", dtype=torch.bfloat16)

hidden_states = torch.randn(2, 16, 2048, device="cuda", dtype=torch.bfloat16)
labels = torch.randint(0, 151944, (2, 16), device="cuda")

output = head(hidden_states, SequenceCausalLMHeadShared(labels=labels))
loss = output.cross_entropy[labels != LM_IGNORE_INDEX].mean()
```

## API Reference

::: d9d.nn.head
