import dataclasses
from typing import Literal, Protocol, overload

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
        """Returns the segment index of each token in the packed row."""
        positions = torch.arange(seq_len, device=self.cu_seqlens.device)
        return torch.bucketize(positions, self.cu_seqlens[1:-1], right=True)


class SparseAttention(Protocol):
    """Protocol for causal attention over a batch or a packed row, optionally returning a scalar indexer KL."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes attention with the same shape as the input and the requested auxiliary loss."""
        ...

    @overload
    def __call__(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...
