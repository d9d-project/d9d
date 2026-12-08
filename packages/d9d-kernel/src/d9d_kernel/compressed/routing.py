import torch

from ..dsa.device import supports_sparse_triton
from ..dsa.scores import causal_index_scores
from ..dsa.topk import topk_selector


@torch.no_grad()
def select_compressed_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    gates: torch.Tensor,
    count: int,
    ratio: int,
    *,
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Scores completed compressor windows for each query.

    The score of a block is the sum over the heads of the gated ReLU of the index dot products. Each query selects
    the blocks with the highest scores among the complete blocks within its bounds.

    Args:
        q: Index queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Index keys of the compressed blocks. Shape: ``(batch, seq_len // ratio, head_dim)``.
        gates: Weight of each head. Shape: ``(batch, seq_len, heads)``.
        count: Number of blocks to select for each query.
        ratio: Number of tokens in one compressed block.
        bounds: Lower and exclusive upper bounds of the blocks that each query can select, on top of the complete
            blocks, or ``None``. Shape: ``(seq_len,)`` each.

    Returns:
        Selected block IDs padded with ``-1``. Shape: ``(batch, seq_len, min(count, seq_len // ratio))``.

    Raises:
        ValueError: If the input shapes, devices, compression ratio or count are incompatible.
    """
    batch, seq, heads, dim = q.shape
    if (
        k.ndim != 3
        or min(ratio, count) < 1
        or k.shape != (batch, seq // ratio, dim)
        or gates.shape != q.shape[:3]
        or not (q.device == k.device == gates.device)
    ):
        raise ValueError(
            "Expected q of shape (batch, seq_len, heads, head_dim), k of shape (batch, seq_len // ratio, head_dim), "
            "gates of shape (batch, seq_len, heads), positive count and ratio, and all tensors on one device, got "
            f"q ({tuple(q.shape)}), k ({tuple(k.shape)}), gates ({tuple(gates.shape)}), count ({count}) "
            f"and ratio ({ratio})."
        )
    count = min(count, k.size(1))
    if not batch:
        return torch.empty((batch, seq, count), device=q.device, dtype=torch.int32)
    pos = torch.arange(seq, device=q.device, dtype=torch.int32)
    if count == k.size(1):
        ids = pos[:count].expand(batch, seq, -1)
        excluded = ids >= (pos[:, None] + 1) // ratio
        if bounds is not None:
            lo, hi = bounds
            excluded = excluded | (ids < lo[:, None]) | (ids >= hi[:, None])
        return ids.masked_fill(excluded, -1)
    ids = pos.new_empty((batch, seq, count))
    fused = supports_sparse_triton(q) and q.dtype == k.dtype and heads <= 64 and dim <= 128
    if fused:
        q, k, gates = q.contiguous(), k.contiguous(), gates.contiguous()
    hopper = fused and torch.cuda.get_device_capability(q.device) == (9, 0)
    budget = 1 << (26 if hopper else 24)
    chunk = max(1, budget // max(1, batch * k.size(1) * (1 if fused else heads)))
    select = topk_selector(q.device, k.size(1), count)
    for start in range(0, seq, chunk):
        end = min(seq, start + chunk)
        width = max(count, end // ratio)
        if fused:
            scores = causal_index_scores(
                q, k, gates, start, end - start, key_count=width, compression_ratio=ratio, scale=1.0
            )
        else:
            with torch.autocast(q.device.type, enabled=False):
                dots = torch.einsum("brhd,bkd->brhk", q[:, start:end].float(), k[:, :width].float())
                scores = (dots.relu() * gates[:, start:end, :, None].float()).sum(2)
            scores.masked_fill_(pos[:width] >= (pos[start:end, None] + 1) // ratio, -torch.inf)
        if bounds is not None:
            lo, hi = bounds
            scores.masked_fill_((pos[:width] < lo[start:end, None]) | (pos[:width] >= hi[start:end, None]), -torch.inf)
        ids[:, start:end] = select(scores, count)
    return ids
