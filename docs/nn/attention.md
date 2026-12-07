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

A producer can share its projected K/V with later layers, as in [Gemma 4](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py). Construct each consumer with `reuse_kv=True`. Pass the last producer's pair for the same attention type, positions and packed batch. Consumers have their own query and output projections. Gradients from every consumer flow back to the producer's K/V projections.

```python
x, kv = producer(x, rope, pack, return_kv=True)
x = consumer(x, rope, pack, shared_kv=kv)
```

### Multi-Head Latent Attention

`MultiHeadLatentAttention` implements Multi-Head Latent Attention (MLA) from [DeepSeek-V2](https://arxiv.org/abs/2405.04434).

*   Uses a pluggable [SDPA backend](#scaled-dot-product-attention-backends).
*   Uses [rotary position embedding](./positional.md).

### Calling a sparse attention layer

DSA (GQA or MLA), Qwen, MiniMax and compressed attention implement `d9d.nn.attention.SparseAttention`.
Pass hidden states, the layer's rotary embeddings and optional `VarlenMetadata` in that order.

```python
output = layer(hidden_states, position_embeddings, varlen)
output, kl = layer(hidden_states, position_embeddings, varlen, return_indexer_loss=True)
```

The output has the shape of the hidden states. The auxiliary loss is a scalar on the same device.
HCA returns zero because it uses every visible compressed entry.

### DeepSeek Sparse Attention

A `LightningIndexer` ranks causal keys for each query by a weighted sum of per-head ReLU dot products. The attention heads share the selected token indices. `GroupedQuerySparseAttention` applies this selection to grouped-query attention. `MultiHeadLatentSparseAttention` applies it to the expanded per-head keys and values of the training-time MLA projection. The indexer rotates the leading dimensions of its queries and keys with the layer's position embeddings. [DeepSeek-V3.2, section 2.1](https://arxiv.org/abs/2512.02556)

Padding, causal constraints and packed sequence boundaries apply before top-k. Pass the same `VarlenMetadata` to the layer and to `indexer_loss` for packed training. An additive mask can supply a finite bias or exclude a key with `-inf`. Boolean masks use PyTorch's convention of `True` for allowed keys. With a per-head mask the indexer ranks each key using the largest bias across heads, and each attention head retains its own bias. A query with no available keys has zero attention output and contributes zero to the indexer loss.

#### CUDA kernels

By default, FP16 and BF16 layers with Q/K widths up to 256 on NVIDIA GPUs of compute capability 8.0 and above read the selected K/V rows directly. Hopper groups query heads that share a KV head for BF16 training. FP16 backward uses FP32 score gradients. On B200 and B300, aligned K/V rows can use Blackwell TMA gather. Other layouts and CUDA architectures use strided loads. The indexer keeps projected queries, keys and gates in the training dtype. It accumulates logits and reduces heads in FP32, scoring each causal query chunk only against its reachable key prefix.

Triton times a small set of tile sizes and warp counts on first use. Backward also tries interleaving query positions to reduce contention when they update the same key and value gradients. Later calls reuse the chosen configuration. CUDA graph capture uses a previously measured configuration when available and a fixed launch otherwise.

Pass `TorchSdpaBackendConfig()` or `EagerSdpaBackendConfig()` to use an explicit dense mask. The layer also uses the dense path for FP32, deterministic algorithms and differentiable attention biases. For H100 training with 128- or 192-wide Q/K heads and no external mask, the default can use fused masked SDPA when the selection covers at least a quarter of the sequence, the sequence is a multiple of eight, and the square mask has at most 2²⁶ entries. A single sequence with full top-k coverage and no external mask runs ordinary causal attention. When top-k covers the longest segment in a packed row, the layer uses segment-local causal indices directly.

On Hopper, an eight-head BF16 indexer of width 64 with top-k 2048 uses grouped selection for unpacked causal sequences of at least 65,536 tokens without an external mask. For long prefixes it ranks groups of eight adjacent keys by their maximum, then selects the top 2048 keys from the best 2048 groups.

The selector uses PyTorch top-k by default on Hopper. On B200 and B300 it uses DeepSelect when its optional CUDA extension is installed, top-k is at most 4096 and the FP32 score rows meet the extension's alignment and width requirements. Other shapes use PyTorch. Set `D9D_DSA_TOPK_BACKEND=torch` to force PyTorch, or `D9D_DSA_TOPK_BACKEND=deepselect` to use an extension built for the local GPU. H100 requires an SM90a build. [DeepSelect build and installation](https://github.com/deepseek-ai/DeepSelect)

#### Training the indexer

Use `layer.indexer_loss(hidden_states, position_embeddings, attention_mask=mask)` for dense warm-up. It distils the full causal history. During sparse training, request the auxiliary loss in the layer's forward. The attention and KL then use the exact same top-k indices, including for tied scores and interleaved microbatches. The teacher reuses the attention Q/K projections and averages the distributions of heads with at least one available key. The KL is accumulated in FP32 and only trains the indexer projections. For long BF16 sequences on Hopper with one batch row and no attention bias, the selected KL can accumulate the indexer gradients in FP32 as it processes each query chunk. The 32-query-head, 8-KV-head GQA layer can reuse the attention scores for its teacher. Other supported CUDA shapes retain one score derivative per selected key within the memory budget and recompute the teacher during backward when the selection exceeds it.

```python
output, aux_loss = layer(hidden_states, position_embeddings, attention_mask=mask, return_indexer_loss=True)
```

Both sparse training and `indexer_loss` enter the regular layer forward so FSDP and HSDP run their parameter hooks. If you shard the indexer or inner attention independently, also register `"project"` on the sharded indexer and `"project_query_key_value"` on the sharded attention for their projection calls.

To time attention with precomputed indices, the complete projected layer and the layer with sparse KL, use the benchmark in the test package.

```bash
uv run python -m d9d_dev.nn.attention.dsa.benchmark --layer gqa --seq 8192 --top-k 256
uv run python -m d9d_dev.nn.attention.dsa.benchmark --layer mla --seq 2048 --top-k 256
```

To measure a full training layer on one GPU, run the same benchmark with `--layer dsa`, `mla`, `qsa`, `msa`, `csa` or `hca`. It reports forward, backward, total time and peak allocated memory. HCA uses every completed summary.

```bash
uv run python -m d9d_dev.nn.attention.qsa.benchmark --layer qsa --seq 262144 --budget 2048 --reps 5
```

#### Cross-layer index sharing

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

#### Pooled index keys

Set `index_kpool=4` on an MLA producer to rank complete groups of four using per-channel learned pooling. A budget of 2048 selects up to 512 groups. Each query also attends to the zero to three visible tokens in its incomplete group. Groups start anew at each packed document. Use `varlen` to separate documents. Pairwise attention biases are unsupported in this mode. [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)

On H100, the absorbed BF16 MLA path for 16 heads, 128-channel content queries and values, a 512-channel KV latent and 64 RoPE channels reads the latent once per selected key tile. Its backward adds the key and value contributions to the latent gradient in FP32 before writing it. With four-token pools and a budget of 2,048 tokens, backward groups these updates by key range and reduces the query gradients in a separate pass. This schedule applies to a single batch row of 65,536 to 262,144 tokens, including packed documents.

The d9d auxiliary objective sums each teacher head's attention probabilities within each selected complete group, then averages over heads. The student learns this conditional distribution over groups. On Hopper the long-context BF16 path groups queries by their selected pool so that one tile of projected teacher keys serves multiple queries. During warm-up it learns over all complete groups. For independently sharded inner MLA, register `project_query_latent` as an FSDP forward method alongside `project_query_key_value` when using a low-rank query projection.

### Qwen Sparse Attention

`QwenSparseAttention` routes each query to complete four-token blocks within its document. With `token_budget=2048`, it selects up to 512 blocks and includes up to three visible tokens from the current incomplete block. Use `return_indexer_loss=True` to receive the GQA output and the mean block-level KL. During dense distillation, `layer.indexer_loss(hidden_states, position_embeddings, varlen)` trains the indexer against all visible blocks. [Qwen3.8-Next technical report](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2)

When the budget covers all blocks, routing enumerates the completed blocks within each document. On the selected path, the GQA layer and the KL teacher reuse the same token indices. Devices and dtypes outside the fused attention path use chunked PyTorch operations on selected keys.

### MiniMax Sparse Attention

`MiniMaxSparseAttention` selects historical blocks independently for each KV group using the largest token score in each block. The current causal block always occupies one slot. `return_indexer_loss=True` returns the projected output and the mean token-level KL. `indexer_warmup=True` returns dense GQA outputs and the full-history KL for joint training. [MiniMax Sparse Attention](https://arxiv.org/html/2606.13392v1#S3.SS2)

When every document fits within the block budget, the layer uses causal GQA and skips routing. Selected attention uses a chunked PyTorch implementation on devices or dtypes outside the fused path.

### DeepSeek-V4 compressed attention

`CompressedSparseAttention` combines a sliding window, a learned per-head softmax sink and shared compressed keys and values. With `compress_ratio=4` (CSA), a separate indexer selects completed overlapping summaries. With `compress_ratio=128` (HCA), every completed nonoverlapping summary is visible. Supply interleaved RoPE embeddings for the trailing rotary dimensions. Both modes support packed training. CSA can return an auxiliary KL over its selected compressed entries with `return_indexer_loss=True`. The implementation uses floating-point projections for training. [DeepSeek-V4 reference](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py)

For FSDP with different document counts across ranks, shard the complete CSA or HCA layer. A separately sharded compressor would enter its collectives once per document.

CSA skips scoring when the budget covers every completed summary. With KL enabled, the teacher scores the local window and selected summaries. The student accumulates gradients for shared keys in FP32. Its fused backward reuses the gradient of each selected score. Longer segments recompute those gradients to bound the saved activations.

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

### Kimi Delta Attention

`d9d.nn.attention.linear.KimiDeltaAttention` applies a learned decay per key channel. Its short convolution and delta-rule state reset at each packed document. Install the `linear-attention` extra for the FLA kernels. CUDA training on Ampere and newer NVIDIA GPUs uses chunked KDA for BF16 and FP16 inputs with head width up to 256. The reference recurrence also supports CPU checks. [Kimi Linear](https://arxiv.org/abs/2510.26692)

```python
from d9d.nn.attention.linear import KimiDeltaAttention

layer = KimiDeltaAttention(hidden_size=2048, num_heads=16, head_dim=128)
output = layer(hidden_states, varlen=pack)
```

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
