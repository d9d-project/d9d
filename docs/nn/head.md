# Model Heads

## About

The `d9d.nn.head` package provides task heads. A task head turns backbone hidden states into a typed output. Each head takes the hidden states and its own shared input, such as labels or a pooling mask.

## Heads

### Causal Language Modelling

`SplitLanguageModellingHead` computes the per-token cross-entropy loss for causal language modeling. Labels equal to `LM_IGNORE_INDEX` are ignored.

It computes the loss with the [linear cross-entropy kernel](../kernel/linear_cross_entropy.md), which does not materialize the logits. By default, the backward pass skips logits with little softmax mass (`grad_threshold=2**-5`), at a small cost to the gradients of single tokens. [Skipping Light Logits](../kernel/linear_cross_entropy.md#skipping-light-logits) describes the cost. Set `grad_threshold=0` for exact gradients. For reinforcement learning, set `temperature` of `SequenceCausalLMHeadShared` to the sampling temperature: the negated loss is then the log-probability of each sampled token at that temperature.

The vocabulary can consist of several independent splits, like in [`SplitTokenEmbeddings`](./embedding.md).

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
