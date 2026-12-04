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


def row_segments(batch: int, seq_len: int, device: torch.device) -> VarlenMetadata:
    """Returns the segments of a batch in which every row is one segment.

    Args:
        batch: The number of rows.
        seq_len: The length of each row.
        device: The device of the inputs.

    Returns:
        The segment boundaries of the rows, flattened one after another.
    """
    cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=device)
    return VarlenMetadata(cu_seqlens=cu_seqlens, max_seqlen=seq_len)
