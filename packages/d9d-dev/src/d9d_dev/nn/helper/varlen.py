from collections.abc import Sequence

import torch
from d9d.nn.attention import VarlenMetadata


def build_varlen(segment_lengths: Sequence[int], device: torch.device | str = "cuda") -> VarlenMetadata:
    """Builds the ``VarlenMetadata`` of a row with segments of the given lengths."""
    cu_seqlens = torch.tensor([0, *segment_lengths], device=device).cumsum(0).to(torch.int32)
    return VarlenMetadata(cu_seqlens=cu_seqlens, max_seqlen=max(segment_lengths))
