import dataclasses

import torch


@dataclasses.dataclass
class VarlenMetadata:
    """The segment boundaries of a concatenated row.

    Attention with this metadata is block-diagonal: a token attends only to tokens of its own segment. The row is
    the only row of the batch, and the segments cover all of it: ``cu_seqlens[-1]`` must equal ``seq_len``.

    Attributes:
        cu_seqlens: The start of each segment followed by ``seq_len``, in ``torch.int32``. Segment ``i`` spans the
            positions ``cu_seqlens[i]`` to ``cu_seqlens[i + 1] - 1``. It is on the device of the inputs.
            Shape: ``(num_segments + 1,)``.
        max_seqlen: The length of the longest segment.
    """

    cu_seqlens: torch.Tensor
    max_seqlen: int

    def segment_ids(self, seq_len: int) -> torch.Tensor:
        """Returns the zero-based segment index of each token position without host synchronization.

        Args:
            seq_len: Total length of the concatenated row.

        Returns:
            Segment index per token position in ``torch.int64``. Shape: ``(seq_len,)``.
        """
        positions = torch.arange(seq_len, device=self.cu_seqlens.device, dtype=self.cu_seqlens.dtype)
        return torch.searchsorted(self.cu_seqlens[1:], positions, right=True)

    def segment_bounds(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns inclusive start and exclusive end token positions of each token's segment.

        Args:
            seq_len: Total length of the concatenated row.

        Returns:
            Tuple ``(starts, ends)``, each with the dtype of ``cu_seqlens`` and shape ``(seq_len,)``.
        """
        seg = self.segment_ids(seq_len)
        return self.cu_seqlens[seg], self.cu_seqlens[seg + 1]
