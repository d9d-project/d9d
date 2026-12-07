"""Eager fp32 references of the MiniMax block routing kernels."""

import torch
import torch.nn.functional as F


def block_maxima_torch(q: torch.Tensor, k: torch.Tensor, block: int) -> torch.Tensor:
    """Maximum dot product of each query head with the tokens of each key block: (batch, seq_len, heads, blocks)."""
    seq = k.size(1)
    dots = torch.einsum("bqhd,bsd->bqhs", q.float(), k.float())
    blocks = -(-seq // block)
    return F.pad(dots, (0, blocks * block - seq), value=-torch.inf).unflatten(-1, (blocks, block)).amax(-1)


def closed_block_scores_torch(q: torch.Tensor, k: torch.Tensor, block: int) -> torch.Tensor:
    """Block maxima of the blocks that end before the query's own block, ``-inf`` for the others."""
    scores = block_maxima_torch(q, k, block)
    current = torch.arange(q.size(1), device=q.device) // block
    closed = torch.arange(scores.size(-1), device=q.device) < current[:, None]
    return scores.masked_fill(~closed[:, None, :], -torch.inf)
