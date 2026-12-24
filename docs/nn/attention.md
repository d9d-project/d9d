# Attention Layers

## About

The `d9d.nn.attention` package provides softmax and linear attention layers. Softmax attention layers compute scaled dot-product attention (SDPA) with a pluggable backend.

## Softmax Attention

### Windows

A softmax attention layer takes a `window`, an `AttentionWindow(left, right)` with the sides of FlashAttention. A query sees the keys of its segment at most `left` positions before it and at most `right` positions after it. `None` leaves a side unbounded. A negative side makes the query skip the keys closest to it: `AttentionWindow(None, -4)` sees only the keys at least 4 positions before the query, and `AttentionWindow(-3, None)` only the keys at least 3 positions after it.

| Attention                  | `window`                       |
|:---------------------------|:-------------------------------|
| Causal                     | `AttentionWindow(None, 0)`     |
| Bidirectional              | `AttentionWindow(None, None)`  |
| Causal window of 1024 keys | `AttentionWindow(1023, 0)`     |
| All but the last 1024 keys | `AttentionWindow(None, -1024)` |

A window must not be empty, so `AttentionWindow` raises if `-right` exceeds `left`.

### Grouped-Query Attention

`GroupedQueryAttention` implements [Grouped-Query Attention](https://arxiv.org/abs/2305.13245). If `num_key_value_heads` equals `num_attention_heads`, it works as Multi-Head Attention. If `num_key_value_heads` is 1, it works as Multi-Query Attention.

*   Uses a pluggable [SDPA backend](#scaled-dot-product-attention-backends).
*   Uses [rotary position embedding](./positional.md), optionally on a part of each head (`rope_dim`).
*   Supports optional [QK Normalization](https://arxiv.org/abs/2302.05442).
*   Supports optional sigmoid output gating.

### Multi-Head Latent Attention

`MultiHeadLatentAttention` implements Multi-Head Latent Attention (MLA) from [DeepSeek-V2](https://arxiv.org/abs/2405.04434).

*   Uses a pluggable [SDPA backend](#scaled-dot-product-attention-backends).
*   Uses [rotary position embedding](./positional.md).

### DeepSeek Sparse Attention

`GroupedQuerySparseAttention` and `MultiHeadLatentSparseAttention` implement [DeepSeek Sparse Attention (DSA)](https://arxiv.org/abs/2512.02556). Each layer pairs its QKV projections with a `LightningIndexer` that scores causal keys and selects the top-$k$ positions per query.

*   **Sparse forward**: `forward(..., return_indexer_loss=True)` returns a `SparseAttentionOutput` containing `output` and the optional auxiliary KL distillation `indexer_loss`. Gradients from `indexer_loss` update only the indexer; main attention gradients update only the attention projections.
*   **Dense warm-up**: `indexer_loss(...)` distills the full causal attention distribution into the indexer without running sparse attention.
*   **Short sequences**: When `index_top_k` covers the sequence (or the longest packed segment), attention falls back to the configured dense SDPA backend.
*   **KV absorption (MLA)**: Pass `absorb_kv_projection=True` to `MultiHeadLatentSparseAttention` to fold `kv_up_proj` into queries on sparse paths so attention and teacher KL operate directly on the shared KV latent.

```python
# Stage 1: dense warm-up of the lightning indexer
loss = layer.indexer_loss(hidden_states, position_embeddings, varlen)

# Stage 2: joint sparse training
result = layer(hidden_states, position_embeddings, varlen, return_indexer_loss=True)
out, kl = result.output, result.indexer_loss
```

#### Cross-Layer Index Sharing

With [IndexCache](https://arxiv.org/abs/2603.12201), a producing `MultiHeadLatentSparseAttention` layer computes key routing once and shares it with downstream `SharedMultiHeadLatentSparseAttention` consumers. Consumers project their own Q, K and V and distill their attention distributions back into the producer's indexer. Producer and consumers must live on the same pipeline stage and use identical positions and `varlen` boundaries. Reuse the same immutable `varlen` metadata across layers.

For inference, pass `return_routing=True` alone. The route carries indices and metadata. For distillation, also set `return_indexer_loss=True` on the producer to share its indexer and projected state. Each consumer can request its own loss.

```python
# Sparse training with shared routing
res = producer(x, rope, varlen, return_indexer_loss=True, return_routing=True)
x, route = res.output, res.routing
losses = [res.indexer_loss]
for consumer in consumers:
    c_res = consumer(x, rope, varlen, routing=route, return_indexer_loss=True)
    x = c_res.output
    losses.append(c_res.indexer_loss)

# Dense warm-up with shared routing
kl0, warmup_route = producer.indexer_loss(x, rope, varlen, return_routing=True)
kl1 = consumer.indexer_loss(x_next, rope, varlen, routing=warmup_route)
```

#### Pooled Index Keys (KPool)

Set `index_kpool=4` on `MultiHeadLatentSparseAttention` (or pass a `KPoolIndexer` via `indexer=`) to rank complete four-token microblocks using learned per-channel pooling over normalized keys ([GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)).

*   `index_top_k` counts tokens and must be a positive multiple of 4; each query also attends to the zero to three visible tokens in its current incomplete block.
*   `KPoolIndexer` uses a learned four-token position bias instead of RoPE and works with both `absorb_kv_projection=True` and `SharedMultiHeadLatentSparseAttention`.
*   For the auxiliary KL loss, each teacher head normalizes over tokens in selected complete pools, excluding the tail. The target sums token probabilities within each pool and averages across heads. Warm-up uses all visible complete pools. Documents without a complete pool contribute zero loss and zero indexer gradients.

### Qwen Sparse Attention

`QwenSparseAttention` routes each query to complete four-token microblocks within its document plus up to three trailing causal tokens from the current incomplete block. `token_budget` counts tokens in complete blocks (must be a positive multiple of 4).

*   `forward(..., return_indexer_loss=True)` returns a `SparseAttentionOutput` with `output` and the mean block-level KL `indexer_loss`.
*   `indexer_loss(...)` runs dense warm-up distillation against all complete blocks in each query's causal history.

### Scaled Dot-Product Attention Backends

Attention layers pass the scaled dot-product computation to a backend. A backend computes attention over one key block with one window and returns the output and the log-sum-exp. The available backends are:

| `kind`                | Library                                                          | Windows                         | Gradient of the log-sum-exp | Extra                                 |
|:----------------------|:-----------------------------------------------------------------|:--------------------------------|:----------------------------|:--------------------------------------|
| `"flash_attention_4"` | [FlashAttention 4](https://github.com/Dao-AILab/flash-attention) | All                             | Yes                         | `d9d[backend-sdpa-flash-attention-4]` |
| `"torch"`             | The FlashAttention 2 kernel built into PyTorch                   | `-right <= keys_behind <= left` | No                          | -                                     |
| `"eager"`             | Plain PyTorch ops                                                | All                             | Yes                         | -                                     |

`keys_behind` is 0 unless you split the keys yourself (see [Key Blocks and Sinks](#key-blocks-and-sinks)). So the `"torch"` backend runs every window with `left >= 0` and `right >= 0`. A call of your own with more queries than keys in a segment can also need a FlashAttention 4 or eager backend. The `"torch"` backend raises if it cannot run it.

The `"flash_attention_4"` backend needs `torch.float16` or `torch.bfloat16` inputs and, for the backward pass, a GPU of compute capability 9.0 or higher. On compute capability 10.x, it takes head dimensions up to 128 and the pairs (192, 128) and (256, 256) for the queries and the values. On 9.x, it takes head dimensions up to 256. The `"torch"` backend needs a GPU of compute capability 8.0 or higher and `torch.float16` or `torch.bfloat16` inputs. The `"eager"` backend runs any dtype on any device. It computes in `torch.float32` and is slow, so use it as a fallback and as a correctness reference for the other backends.

### Backend Selection

A layer picks its backend in this order:

1.  The `sdpa_backend` configuration passed to the layer.
2.  The `D9D_BACKEND_AUTO_SDPA` environment variable.
3.  Auto-detection: the first installed backend of the table above that the GPU runs. The `"flash_attention_4"` backend counts only on a GPU of compute capability 9.0 or higher, and the `"torch"` backend on 8.0 or higher.

Auto-detection looks only at what is installed, not at the windows, the dtype or the gradient of the log-sum-exp. A backend raises at a call that its kernel cannot run, e.g. the `"torch"` backend for `torch.float32` inputs or a negative window side. Choose another backend for such a layer.

`D9D_BACKEND_AUTO_SDPA` holds a backend configuration as JSON, keyed by the `kind` field:

```bash
# Force the eager backend.
export D9D_BACKEND_AUTO_SDPA='{"kind": "eager"}'
```

### Key Blocks and Sinks

A layer of your own that attends to its own keys with one window can call `self_attention()`. It takes the query, key and value of shape `(batch, seq_len, num_heads, head_dim)` and an optional `VarlenMetadata`, as `GroupedQueryAttention` does.

`sdpa()` computes one softmax of the queries over several key blocks and an optional sink, with autograd. Each block has its own window and its own `keys_behind`: how many positions its last key is behind the last query. A layer can, for example, attend to near keys with a window and to far keys from a minimum distance.

`sdpa()` merges the blocks with their log-sum-exp. Several key blocks or a sink need a CUDA GPU, with any backend. A query must not see the same key in two blocks. A query that sees no key gets a zero output and a log-sum-exp of `-inf`.

The sink is a key with a zero value. You pass the sink as its scaled score, so a learned sink lives in the layer, not in the backend. Pass a tensor of shape `(num_heads, 1)` for a sink per head, or `(num_heads, total_q)` for a sink per query.

`merge_sdpa_outputs()` and `sdpa_sink_gradient()` are the merge and the sink gradient without autograd, for schedules that call `SdpaBackend.forward()` and `SdpaBackend.backward()` themselves. They run the fused GPU kernels of [`d9d_kernel.attention_merge`](../kernel/attention_merge.md).

A kernel of your own can take extra inputs, e.g. a learned bias per query and head. Pass them in `SdpaQueries.query_inputs` and `SdpaQueries.common_inputs`, and implement `SdpaBackend` with your kernel. The type parameters of `SdpaBackend` are the types of these inputs, e.g. `SdpaBackend[RelativeStates, torch.Tensor]`. The built-in backends are `SdpaBackend[None, None]`, so the type checker rejects extra inputs for them. `query_inputs` hold tensors per query and head, and `common_inputs` hold tensors shared by all queries.

## Linear Attention

### Gated DeltaNet

`GatedDeltaNet` implements [Gated DeltaNet (GDN)](https://arxiv.org/abs/2412.06464). It is a linear attention layer. It combines the delta rule with Mamba-style data-dependent gating and short causal convolutions.

It uses kernels from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and requires the `d9d[linear-attention]` extra.

## Variable-Length Attention

A batch can be one row that concatenates several segments, e.g. the samples of [Sample Concatenation](../data/index.md#sample-concatenation). Pass the segment boundaries to a layer as a `VarlenMetadata` in its `varlen` argument, and the layer keeps the segments separate. Softmax attention layers compute block-diagonal attention. `GatedDeltaNet` restarts its convolution and its recurrent state at every segment.

The batch must contain only this row, and `cu_seqlens[-1]` must equal the row length. The layers do not check this, because the check would wait for the GPU.

Softmax attention layers take no attention mask. Without `varlen`, every row is one segment. Right padding with causal attention needs no mask, because no real token sees the padding after it.

## Usage

### Attention Layer

`GroupedQueryAttention` takes RoPE embeddings from a `RotaryEmbeddingProvider`. Modules use late initialization, so call `reset_parameters()` before use.

```python
import torch

from d9d.nn.attention import GroupedQueryAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import TorchSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingProvider, RotaryEmbeddingStyle

rope = RotaryEmbeddingProvider(
    rope_base=1_000_000,
    head_dim=128,
    max_position_ids=4096,
    style=RotaryEmbeddingStyle.HALF,
).cuda().bfloat16()
attention = GroupedQueryAttention(
    hidden_size=2048,
    num_attention_heads=32,
    num_key_value_heads=4,
    head_dim=128,
    qk_norm_eps=1e-6,
    window=AttentionWindow(None, 0),
    rope_style=RotaryEmbeddingStyle.HALF,
    sdpa_backend=TorchSdpaBackendConfig(),  # Omit to auto-detect
).cuda().bfloat16()
rope.reset_parameters()
attention.reset_parameters()

hidden_states = torch.randn(2, 16, 2048, device="cuda", dtype=torch.bfloat16)
position_ids = torch.arange(16, device="cuda").expand(2, -1)
output = attention(hidden_states, position_embeddings=rope(position_ids), varlen=None)
```

### Near and Far Keys with a Sink

This layer computes causal attention as two key blocks: the last 1024 keys and all keys before them. It adds a sink per query.

```python
import torch
from torch import nn

from d9d.nn.attention import VarlenMetadata
from d9d.nn.attention.sdpa import AttentionWindow, SdpaKeyBlock, SdpaQueries, sdpa
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig, build_sdpa_backend

_WINDOWS = (AttentionWindow(1023, 0), AttentionWindow(None, -1024))


class NearFarAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int):
        super().__init__()
        self.sink_proj = nn.Linear(hidden_size, num_heads)
        # The PyTorch backend cannot skip the nearest keys, so the far block needs FlashAttention 4 or eager.
        self.kernel = build_sdpa_backend(EagerSdpaBackendConfig())
        self._scale = head_dim**-0.5

    def forward(self, hidden, query, key, value, varlen: VarlenMetadata) -> torch.Tensor:
        # query: (total, num_heads, head_dim), key: (total, num_kv_heads, head_dim),
        # value: (total, num_kv_heads, v_head_dim), hidden: (total, hidden_size)
        queries = SdpaQueries(query, varlen.cu_seqlens, varlen.max_seqlen, self._scale, None, None)
        blocks = [
            SdpaKeyBlock(key, value, varlen.cu_seqlens, varlen.max_seqlen, keys_behind=0, window=window)
            for window in _WINDOWS
        ]
        return sdpa(queries, blocks, self.kernel, sink=self.sink_proj(hidden).T).out
```

## API Reference

::: d9d.nn.attention

::: d9d.nn.attention.sdpa

::: d9d.nn.attention.sdpa.backend

::: d9d.nn.attention.sparse

::: d9d.nn.attention.linear
