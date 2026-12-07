from dataclasses import dataclass

import torch
from d9d_kernel.qsa.routing import expand_block_tokens, select_blocks

from ..types import VarlenMetadata


@dataclass(frozen=True)
class Microblocks:
    """Complete four-token blocks and token positions in the final incomplete block of each query."""

    starts: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    tail: torch.Tensor

    @classmethod
    def build(cls, seq: int, device: torch.device, varlen: VarlenMetadata | None) -> "Microblocks":
        pos = torch.arange(seq, device=device, dtype=torch.int32)
        blocks = pos[: seq // 4]
        if varlen is None:
            starts = blocks * 4
            base = torch.zeros_like(pos)
            local = pos
            lo = base
        else:
            cu = varlen.cu_seqlens
            offsets = torch.nn.functional.pad((cu.diff() // 4).cumsum(0, dtype=torch.int32), (1, 0))
            seg = varlen.segment_ids(seq)
            owner = torch.bucketize(blocks, offsets[1:], right=True).clamp_max(cu.numel() - 2)
            # Unused capacity at the end is unreachable for every query.
            starts = (cu[owner] + 4 * (blocks - offsets[owner])).clamp(0, max(0, seq - 4))
            base = cu[seg]
            local = pos - base
            lo = offsets[seg]
        closed = (local + 1) // 4
        tail = (base + closed * 4)[:, None] + pos.new_tensor([0, 1, 2])
        return cls(starts, lo, lo + closed, tail.masked_fill(tail > pos[:, None], -1))

    def tokens(self, ids: torch.Tensor, start: int) -> torch.Tensor:
        """Returns the token indices of selected blocks and the visible tail."""
        return expand_block_tokens(ids, self.starts, self.tail[start : start + ids.size(1)])

    def select(self, q: torch.Tensor, k: torch.Tensor, count: int) -> torch.Tensor:
        """Returns the highest-scoring complete blocks for each query."""
        return select_blocks(q, k, self.lo, self.hi, count)
