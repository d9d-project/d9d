"""Eager fp32 references of the Qwen sparse attention routing kernels."""

import torch

from d9d_kernel_dev.dsa.reference_impl import selected_dots_torch


def block_scores_torch(
    q: torch.Tensor, k: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, rows: torch.Tensor, width: int
) -> torch.Tensor:
    """Sum over index heads of the rectified dot products with the pooled block keys.

    Returns:
        Scores of the given query rows against the first ``width`` blocks, (batch, rows, width), ``-inf``
        outside ``[lo, hi)`` of each query.
    """
    dots = torch.einsum("brhd,bkd->brhk", q[:, rows].float(), k[:, :width].float())
    blocks = torch.arange(width, device=q.device)
    outside = (blocks < lo[rows, None]) | (blocks >= hi[rows, None])
    return dots.relu().sum(2).masked_fill(outside, -torch.inf)


def expand_block_tokens_torch(blocks: torch.Tensor, starts: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """The four tokens of each selected block, ``-1`` for padding, followed by the three tail slots."""
    valid = (blocks >= 0) & (blocks < starts.numel())
    tokens = starts[blocks.clamp(0, starts.numel() - 1).long()][..., None] + torch.arange(4, device=blocks.device)
    tokens = tokens.masked_fill(~valid[..., None], -1).flatten(-2)
    return torch.cat((tokens, tail.expand(*blocks.shape[:2], 3)), -1).to(blocks.dtype)


def selected_block_kl_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    blocks: torch.Tensor,
    tokens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Mean over queries of the KL from the max-pooled attention teacher to the block indexer.

    For each query, every attention head takes the softmax of its scaled logits over all selected tokens, including
    the tail. The head probabilities are summed, max-pooled over the four tokens of each block and normalized over
    the blocks. The student is the softmax of the sum over index heads of the rectified dots with the block keys.
    """
    count = blocks.size(-1)
    with torch.no_grad():
        logits = selected_dots_torch(teacher_q, teacher_k, tokens) * scale
        logits = logits.masked_fill(tokens[:, :, None] < 0, -torch.inf)
        empty = logits.isneginf().all(-1, keepdim=True)
        probs = logits.masked_fill(empty, 0.0).softmax(-1).masked_fill(empty, 0.0)
        pooled = probs.sum(2)[..., : 4 * count].unflatten(-1, (count, 4)).amax(-1)
        total = pooled.sum(-1, keepdim=True)
        target = pooled / total.where(total > 0, 1.0)
    valid = (blocks >= 0) & (blocks < k.size(1))
    student = selected_dots_torch(q, k.unsqueeze(2), blocks).relu().sum(2).masked_fill(~valid, -torch.inf)
    no_block = ~valid.any(-1, keepdim=True)
    log_p = student.masked_fill(no_block, 0.0).log_softmax(-1)
    kl = (torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)).sum()
    return kl / blocks.shape[:2].numel()
