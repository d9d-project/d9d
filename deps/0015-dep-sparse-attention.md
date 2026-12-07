---
DEP: 0015
Title: Sparse attention layer interface
Author: maloimushiy
Type: Feature
Implemented: #190
---

# DEP-0015: Sparse attention layer interface

## Abstract

A training loop can use several sparse attention layers. Each layer has its own routing rule and auxiliary objective.

This proposal introduces a common call for attention output and optional indexer loss.

## Motivation

The DSA prototype in [PR #180](https://github.com/d9d-project/d9d/pull/180) takes an attention mask before rotary embeddings. The Qwen sparse attention prototype takes rotary embeddings immediately after the hidden states.
Training code that switches between the prototypes must change how it passes the same rotary embeddings and packed sequence boundaries.

## Design Proposal

This DEP introduces `d9d.nn.attention.SparseAttention`, a structural protocol for modules with the following forward signature.

```python
def forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    varlen: VarlenMetadata | None = None,
    *,
    return_indexer_loss: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Computes causal attention and optionally the layer's scalar indexer KL."""
    ...
```

Calling the module runs its hooks. The default call returns a tensor with the shape of the hidden states.
With `return_indexer_loss=True`, the result is a pair containing that tensor and a scalar on the same device.
HCA uses every visible summary and returns zero for its auxiliary loss.

Rotary embeddings follow each layer's layout. Packed rows use the same segment boundaries for attention and indexer training.

## Usage

```python
from d9d.nn.attention import SparseAttention, VarlenMetadata

def training_loss(layer: SparseAttention, x, rope, pack: VarlenMetadata):
    output, kl = layer(x, rope, pack, return_indexer_loss=True)
    return output.square().mean() + kl
```

## Backward Compatibility

Users of the DSA prototype in PR #180 replace `layer(x, mask, rope, pack)` with `layer(x, rope, pack, attention_mask=mask)`.
Apply the same argument change to `layer.indexer_loss`. Omit the keyword when the mask is absent.

## Alternatives Considered

### Accept any PyTorch module

PyTorch's `nn.Module` accepts calls with arbitrary arguments. An annotation of that type does not specify whether a caller can request the auxiliary loss.

### Dispatch on the concrete layer

The benchmark can supply each layer's arguments separately. Every caller that switches architectures would then need the same dispatch.

## Deferred Work

Warm-up objectives remain architecture-specific. MiniMax trains attention and its indexer together during warm-up, while DSA and Qwen expose a standalone distillation loss.
