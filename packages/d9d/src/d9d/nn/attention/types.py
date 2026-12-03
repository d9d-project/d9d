import dataclasses

import torch


@dataclasses.dataclass
class VarlenMetadata:
    """The segment boundaries of a row that concatenates several sequences.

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
