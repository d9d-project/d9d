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

### Calling a Sparse Attention Layer

These sparse attention layers implement `d9d.nn.attention.SparseAttention`. Pass hidden states, the layer's rotary embeddings and optional `VarlenMetadata` in that order.

```python
output = layer(hidden_states, position_embeddings, varlen)
output, kl = layer(hidden_states, position_embeddings, varlen, return_indexer_loss=True)
```

The output has the shape of the hidden states. The auxiliary loss is a scalar on the same device.

### DeepSeek Sparse Attention

A `LightningIndexer` ranks causal keys for each query by a weighted sum of per-head ReLU dot products. The attention heads share the selected token indices. `GroupedQuerySparseAttention` applies this selection to grouped-query attention. `MultiHeadLatentSparseAttention` applies it to the expanded per-head keys and values of the training-time MLA projection. `index_top_k` is the number of tokens each query selects.

The indexer rotates the leading dimensions of its queries and keys with the layer's position embeddings. As in DeepSeek-V3.2, MLA projects the indexer queries from its query bottleneck, and the shared index key passes a LayerNorm. For an independently sharded inner MLA with a low-rank query projection, register `project_query_latent` as an FSDP forward method alongside `project_query_key_value`. [DeepSeek-V3.2, section 2.1](https://arxiv.org/abs/2512.02556)

Padding, causal constraints and packed sequence boundaries apply before top-k. Pass the same `VarlenMetadata` to the layer and to `indexer_loss` for packed training. A query with no available keys has zero attention output and contributes zero to the indexer loss.

An additive mask can supply a finite bias or exclude a key with `-inf`. Boolean masks use PyTorch's convention of `True` for allowed keys. With a per-head mask the indexer ranks each key using the largest bias across heads, and each attention head retains its own bias.

#### CUDA Kernels

By default, fp16 and bf16 layers with Q/K widths up to 256 on NVIDIA GPUs of compute capability 8.0 and above read the selected K/V rows directly. [Sparse Attention Kernels](../kernel/sparse_attention.md#how-it-works) describes how the kernels run on each GPU.

Pass `TorchSdpaBackendConfig()` or `EagerSdpaBackendConfig()` to use an explicit dense mask. The layer also uses the dense path for fp32, deterministic algorithms and differentiable attention biases. A single sequence with full top-k coverage and no external mask runs ordinary causal attention.

On Hopper, an eight-head bf16 indexer of width 64 with top-k 2048 selects in two stages for unpacked causal sequences of at least 65536 tokens without an external mask. For long prefixes it ranks blocks of eight adjacent keys by their largest key score. It then selects the top 2048 keys from the best 2048 of these eight-key blocks.

The selector uses PyTorch top-k by default on Hopper. On B200 and B300 it uses DeepSelect when its optional CUDA extension is installed, top-k is at most 4096 and the fp32 score rows meet the extension's alignment and width requirements. Other shapes use PyTorch. Set `D9D_DSA_TOPK_BACKEND=torch` to force PyTorch, or `D9D_DSA_TOPK_BACKEND=deepselect` to use an extension built for the local GPU. H100 requires an SM90a build. [DeepSelect build and installation](https://github.com/deepseek-ai/DeepSelect)

#### Training the Indexer

Use `layer.indexer_loss(hidden_states, position_embeddings, attention_mask=mask)` for dense warm-up. It distills the full causal history. During sparse training, request the auxiliary loss in the layer's forward. The attention and KL then use the exact same top-k indices, including for tied scores and interleaved microbatches. The teacher reuses the attention Q/K projections and averages the distributions of heads with at least one available key. The KL is accumulated in fp32 and only trains the indexer projections.

```python
output, aux_loss = layer(hidden_states, position_embeddings, attention_mask=mask, return_indexer_loss=True)
```

Both sparse training and `indexer_loss` enter the regular layer forward so FSDP and HSDP run their parameter hooks. If you shard the inner attention independently, also register `"project_query_key_value"` on it for the projection calls of the indexer target. The indexer needs no registration: the layer calls its `forward()`.

To measure a full training step, including routing, indexer KL and backward, run the layer benchmark on one GPU. `--budget` is the number of tokens each query selects.

```bash
uv run python -m d9d_dev.nn.attention.benchmark --layer dsa --seq 262144 --budget 2048
```

#### Cross-Layer Index Sharing

With [IndexCache](https://arxiv.org/abs/2603.12201), an MLA producer ranks keys once for several layers. Construct its consumers with `reuse_indices=True`. Every layer projects its own attention Q/K/V. Use the same positions, mask and document boundaries throughout a group. Keep the route local to the current forward.

```python
(x, kl), route = producer(x, rope, pack, return_indexer_loss=True, return_routing=True)
losses = [kl]
for layer in consumers:
    x, kl = layer(x, rope, pack, routing=route, return_indexer_loss=True)
    losses.append(kl)
indexer_loss = torch.stack(losses).mean()
```

For dense warm-up, obtain `(kl, route)` with `producer(x, rope, pack, indexer_warmup=True, return_routing=True)`. Each consumer takes its own layer input in `consumer.indexer_loss(x, rope, pack, routing=route)`. For attention alone, omit `return_indexer_loss` everywhere and unpack the producer result as `x, route`.

#### Pooled Index Keys

Set `index_kpool=4` on an MLA producer to rank complete four-token blocks by the pooled key of each block, learned per channel. `index_top_k` still counts tokens, so a budget of 2048 selects up to 512 blocks. Each query also attends to the zero to three visible tokens in its incomplete block. Blocks start anew at each packed document. Use `varlen` to separate documents. Pairwise attention biases are unsupported in this mode. [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)

Set `absorb_kv_projection=True` to fold the key part of `kv_up_proj` into each query and attend to the shared KV latent. The layer then reads `kv_up_proj.weight` directly, so forward hooks and adapters of `kv_up_proj` do not apply. On H100, a fused bf16 kernel runs this mode for 16 heads, a 512-channel KV latent and 64 RoPE channels.

The d9d auxiliary objective sums each teacher head's attention probabilities within each selected complete block, then averages over heads. The student learns this conditional distribution over blocks. During warm-up it learns over all complete blocks.

### Qwen Sparse Attention

`QwenSparseAttention` routes each query to complete four-token blocks within its document. `token_budget` counts tokens: with `token_budget=2048`, it selects up to 512 blocks and includes up to three visible tokens from the current incomplete block. Use `return_indexer_loss=True` to receive the GQA output and the mean block-level KL. During dense distillation, `layer.indexer_loss(hidden_states, position_embeddings, varlen)` trains the indexer against all visible blocks. [Qwen3.8-Next technical report](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2)

When the budget covers all blocks, routing enumerates the completed blocks within each document. On the selected path, the GQA layer and the KL teacher reuse the same token indices. Devices and dtypes outside the fused attention path use chunked PyTorch operations on selected keys.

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

::: d9d.nn.attention.linear
