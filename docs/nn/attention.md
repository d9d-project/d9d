# Attention Layers

## About

The `d9d.nn.attention` package provides softmax and linear attention layers. Softmax attention layers compute scaled dot-product attention (SDPA) with a pluggable backend.

## Softmax Attention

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
*   `v_head_dim` must not exceed `qk_nope_head_dim + qk_rope_head_dim`.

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

Use `layer.indexer_loss(hidden_states, attention_mask, position_embeddings)` for dense warm-up. It distils the full causal history. During sparse training, request the auxiliary loss in the layer's forward. The attention and KL then use the exact same top-k indices, including for tied scores and interleaved microbatches. The teacher reuses the attention Q/K projections and averages the distributions of heads with at least one available key. The KL is accumulated in FP32 and only trains the indexer projections. For up to 4096 selected keys on supported CUDA shapes, backward reuses the saved score derivative and recomputes the indexer dot products. Once those derivatives exceed the chunk memory budget, backward also recomputes the target.

```python
output, aux_loss = layer(hidden_states, attention_mask, position_embeddings, return_indexer_loss=True)
```

Both sparse training and `indexer_loss` enter the regular layer forward so FSDP and HSDP run their parameter hooks. If you shard the indexer or inner attention independently, also register `"project"` on the sharded indexer and `"project_query_key_value"` on the sharded attention for their projection calls.

To time attention with precomputed indices, the complete projected layer and the layer with sparse KL, use the benchmark in the test package.

```bash
uv run python -m d9d_dev.nn.attention.dsa.benchmark --layer gqa --seq 8192 --top-k 256
uv run python -m d9d_dev.nn.attention.dsa.benchmark --layer mla --seq 2048 --top-k 256
```

### Scaled Dot-Product Attention Backends

Attention layers pass the scaled dot-product computation to a backend. The available backends are:

| `kind`                | Library                                                          | Sliding window | Learnable sinks | Explicit mask | Variable length    | Extra                                 |
|:----------------------|:-----------------------------------------------------------------|:---------------|:----------------|:--------------|:-------------------|:--------------------------------------|
| `"flash_attention_4"` | [FlashAttention 4](https://github.com/Dao-AILab/flash-attention) | Yes            | Yes             | No            | Yes                | `d9d[backend-sdpa-flash-attention-4]` |
| `"flash_attention_2"` | [FlashAttention 2](https://github.com/Dao-AILab/flash-attention) | Yes            | No              | No            | Yes                | `d9d[backend-sdpa-flash-attention-2]` |
| `"torch"`             | PyTorch `scaled_dot_product_attention`                           | No             | No              | Yes           | No                 | -                                     |
| `"eager"`             | Plain PyTorch ops                                                | Yes            | Yes             | Yes           | Yes                | -                                     |

The `"torch"` backend can restrict PyTorch to specific kernels (`MATH`, `FLASH_ATTENTION`, `EFFICIENT_ATTENTION`, `CUDNN_ATTENTION`). The `"eager"` backend has no extra dependencies. Use it as a fallback and as a correctness reference for the other backends.

### Backend Selection

A layer picks its backend in this order:

1.  The `sdpa_backend` configuration passed to the layer.
2.  The `D9D_BACKEND_AUTO_SDPA` environment variable.
3.  Auto-detection: the first installed backend that supports the layer, in the order of the table above.

`D9D_BACKEND_AUTO_SDPA` holds a backend configuration as JSON, keyed by the `kind` field:

```bash
# Force the eager backend.
export D9D_BACKEND_AUTO_SDPA='{"kind": "eager"}'

# Force the PyTorch backend and restrict it to the FlashAttention kernel.
export D9D_BACKEND_AUTO_SDPA='{"kind": "torch", "backends": ["FLASH_ATTENTION"]}'
```

## Linear Attention

### Gated DeltaNet

`GatedDeltaNet` implements [Gated DeltaNet (GDN)](https://arxiv.org/abs/2412.06464). It is a linear attention layer. It combines the delta rule with Mamba-style data-dependent gating and short causal convolutions.

It uses kernels from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and requires the `d9d[linear-attention]` extra.

## Variable-Length Attention

A batch can be one row that concatenates several segments, e.g. the samples of [Sample Concatenation](../data/index.md#sample-concatenation). Pass the segment boundaries to a layer as a `VarlenMetadata` in its `varlen` argument, and the layer keeps the segments separate. Softmax attention layers compute block-diagonal attention. `GatedDeltaNet` restarts its convolution and its recurrent state at every segment.

The batch must contain only this row, and `cu_seqlens[-1]` must equal the row length. The layers do not check this, because the check would wait for the GPU. For direct SDPA calls, only the eager backend takes an explicit attention mask together with `varlen`.

## Usage

`GroupedQueryAttention` takes RoPE embeddings from a `RotaryEmbeddingProvider`. Modules use late initialization, so call `reset_parameters()` before use.

```python
import torch

from d9d.nn.attention import GroupedQueryAttention
from d9d.nn.attention.sdpa import TorchSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingProvider, RotaryEmbeddingStyle

rope = RotaryEmbeddingProvider(
    rope_base=1_000_000,
    head_dim=128,
    max_position_ids=4096,
    style=RotaryEmbeddingStyle.HALF,
).cuda()
attention = GroupedQueryAttention(
    hidden_size=2048,
    num_attention_heads=32,
    num_key_value_heads=4,
    head_dim=128,
    qk_norm_eps=1e-6,
    is_causal=True,
    rope_style=RotaryEmbeddingStyle.HALF,
    sdpa_backend=TorchSdpaBackendConfig(),  # Omit to auto-detect
).cuda()
rope.reset_parameters()
attention.reset_parameters()

hidden_states = torch.randn(2, 16, 2048, device="cuda")
position_ids = torch.arange(16, device="cuda").expand(2, -1)
output = attention(hidden_states, attention_mask=None, position_embeddings=rope(position_ids), varlen=None)
```

## API Reference

::: d9d.nn.attention

::: d9d.nn.attention.sdpa

::: d9d.nn.attention.linear
