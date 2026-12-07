from dataclasses import dataclass

import torch
from d9d_kernel.dsa import IndexedKeys
from torch.utils.checkpoint import checkpoint

from .sdpa import AttentionWindow
from .types import VarlenMetadata


@dataclass(frozen=True)
class MiniMaxBlocks:
    """Absolute start positions of selected blocks in batch, token, KV head, block order."""

    indices: torch.Tensor
    size: int

    def tokens(self, group: int, start: int, end: int) -> torch.Tensor:
        """Returns visible tokens of the selected blocks for one KV group."""
        blocks = self.indices[:, start:end, group]
        pos = torch.arange(start, end, device=blocks.device, dtype=torch.int32)
        ids = (
            (blocks[..., None] + torch.arange(self.size, device=blocks.device, dtype=torch.int32))
            .masked_fill_(blocks[..., None] < 0, -1)
            .flatten(2)
        )
        return ids.masked_fill_(ids > pos[:, None], -1)

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        varlen: VarlenMetadata | None,
        window: AttentionWindow,
    ) -> torch.Tensor:
        """Returns causal grouped-query attention over the selected blocks."""
        group = q.size(2) // k.size(2)
        pos = torch.arange(q.size(1), device=q.device, dtype=torch.int32)
        first = None if varlen is None else varlen.cu_seqlens[varlen.segment_ids(q.size(1))]

        def apply(head: int) -> torch.Tensor:
            query = q[:, :, head * group : (head + 1) * group]
            keys = k[:, :, head : head + 1]
            values = v[:, :, head : head + 1]
            ids = self.tokens(head, 0, q.size(1))
            if first is not None:
                ids.masked_fill_(ids < first[:, None], -1)
            if window != AttentionWindow(None, 0):
                ids.masked_fill_(~window.sees(pos[:, None] - ids), -1)
            return IndexedKeys(ids, None).attend(query, keys, values, scale)

        outputs = [
            checkpoint(apply, g, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else apply(g)
            for g in range(k.size(2))
        ]
        return torch.cat(outputs, 2)
