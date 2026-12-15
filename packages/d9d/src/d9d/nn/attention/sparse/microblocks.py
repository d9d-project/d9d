from dataclasses import dataclass

import torch

from ..types import VarlenMetadata

MICROBLOCK_SIZE = 4


@dataclass(frozen=True)
class Microblocks:
    """Layout of complete four-token blocks within one row or a packed batch of documents.

    Attributes:
        starts: Start token index of each complete four-token block (``int32``).
            Shape: ``(num_blocks,)``.
        lo: Inclusive index of the first complete block in each query's document (``int32``).
            Shape: ``(seq_len,)``.
        hi: Exclusive index of the last complete block visible to each query (``int32``).
            Shape: ``(seq_len,)``.
        tail: Up to three visible tokens after each query's last complete block, padded with ``-1``
            (``int32``). Shape: ``(seq_len, 3)``.
    """

    starts: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    tail: torch.Tensor

    @property
    def num_blocks(self) -> int:
        """Total number of complete four-token blocks."""
        return int(self.starts.shape[0])

    @classmethod
    def build(cls, seq_len: int, device: torch.device, varlen: VarlenMetadata | None) -> "Microblocks":
        """Constructs the four-token microblock layout for a sequence or packed row.

        Args:
            seq_len: Total number of tokens.
            device: Target device.
            varlen: Segment boundaries of a concatenated row, or ``None`` if every row is one document.

        Returns:
            ``Microblocks`` layout without creating cross-document blocks.
        """
        positions = torch.arange(seq_len, device=device, dtype=torch.int32)
        if varlen is None:
            num_blocks = seq_len // MICROBLOCK_SIZE
            starts = torch.arange(0, num_blocks * MICROBLOCK_SIZE, MICROBLOCK_SIZE, device=device, dtype=torch.int32)
            lo = torch.zeros(seq_len, device=device, dtype=torch.int32)
            closed = (positions + 1) // MICROBLOCK_SIZE
            hi = closed
            doc_starts = lo
        else:
            cu = varlen.cu_seqlens.to(device=device, dtype=torch.int32)
            seg = varlen.segment_ids(seq_len)
            doc_starts = cu[seg]
            doc_ends = cu[seg + 1]
            local_pos = positions - doc_starts

            is_block_start = (local_pos % MICROBLOCK_SIZE == 0) & (positions + MICROBLOCK_SIZE <= doc_ends)
            starts = torch.nonzero(is_block_start, as_tuple=False).squeeze(-1).to(torch.int32)

            doc_blocks = (cu[1:] - cu[:-1]) // MICROBLOCK_SIZE
            block_offsets = torch.zeros(cu.shape[0], device=device, dtype=torch.int32)
            block_offsets[1:] = doc_blocks.cumsum(0, dtype=torch.int32)
            lo = block_offsets[seg]
            closed = (local_pos + 1) // MICROBLOCK_SIZE
            hi = lo + closed

        tail_offsets = torch.arange(MICROBLOCK_SIZE - 1, device=device, dtype=torch.int32)[None, :]
        tail_tokens = (doc_starts + MICROBLOCK_SIZE * closed)[:, None] + tail_offsets
        tail = tail_tokens.masked_fill(tail_tokens > positions[:, None], -1)
        return cls(starts=starts, lo=lo, hi=hi, tail=tail)

    def members(self) -> torch.Tensor:
        """Returns the four token indices belonging to each complete block.

        Returns:
            Token indices in ``torch.int64``. Shape: ``(num_blocks, 4)``.
        """
        offsets = torch.arange(MICROBLOCK_SIZE, device=self.starts.device, dtype=torch.int64)[None, :]
        return self.starts.to(torch.int64)[:, None] + offsets

    def expand_blocks_with_tail(self, blocks: torch.Tensor) -> torch.Tensor:
        """Expands selected block indices to four token indices each and appends each query's causal tail.

        Args:
            blocks: Selected block indices per query (``-1`` for invalid slots).
                Shape: ``(batch, seq_len, num_selected_blocks)``.

        Returns:
            Token indices per query (``int32``), padded with ``-1``.
            Shape: ``(batch, seq_len, num_selected_blocks * 4 + 3)``.
        """
        batch, seq_len, count = blocks.shape
        device = blocks.device
        tail = self.tail.unsqueeze(0).expand(batch, -1, -1)
        if count == 0 or self.num_blocks == 0:
            if count == 0:
                return tail.contiguous()
            empty_blocks = torch.full((batch, seq_len, count * MICROBLOCK_SIZE), -1, device=device, dtype=torch.int32)
            return torch.cat([empty_blocks, tail], dim=-1)

        valid = (blocks >= 0) & (blocks < self.num_blocks)
        safe = blocks.long().clamp(0, self.num_blocks - 1)
        offsets = torch.arange(MICROBLOCK_SIZE, device=device, dtype=torch.int32)
        block_tokens = self.starts[safe].unsqueeze(-1) + offsets
        block_tokens = block_tokens.masked_fill(~valid.unsqueeze(-1), -1).reshape(
            batch, seq_len, count * MICROBLOCK_SIZE
        )
        return torch.cat([block_tokens, tail], dim=-1)
