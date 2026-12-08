from dataclasses import dataclass

import torch
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.msa.attention import block_attention, supports_block_backward
from torch.utils.checkpoint import checkpoint

from .sdpa import AttentionWindow
from .types import VarlenMetadata


@dataclass(frozen=True)
class MiniMaxBlocks:
    """The blocks that each query of a KV group attends to, as absolute start positions.

    Attributes:
        indices: The first token of each selected block, ``-1`` for padding.
            Shape: ``(batch, seq_len, num_kv_heads, num_blocks)``.
        size: The number of tokens in a block.
        routed: Whether each query selects distinct closed blocks followed by its own causal block, as the MiniMax
            indexer does. The block backward kernel of H100 requires it.
    """

    indices: torch.Tensor
    size: int
    routed: bool = False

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
        """Computes causal grouped-query attention over the selected blocks.

        Returns:
            Attended values for each query head.

        Raises:
            ValueError: If the block selection does not match the projected queries, keys and values.
        """
        if (
            q.ndim != 4
            or k.ndim != 4
            or v.ndim != 4
            or self.indices.ndim != 4
            or k.shape[:2] != q.shape[:2]
            or v.shape[:3] != k.shape[:3]
            or self.indices.shape[:3] != k.shape[:3]
            or k.size(-1) != q.size(-1)
            or min(self.size, q.size(2), k.size(2), q.size(-1), v.size(-1)) < 1
            or q.size(2) % k.size(2)
            or self.indices.dtype not in {torch.int32, torch.int64}
            or not (q.dtype == k.dtype == v.dtype and q.is_floating_point())
            or any(t.device != q.device for t in (k, v, self.indices))
        ):
            raise ValueError(
                f"MiniMax block indices ({tuple(self.indices.shape)}, {self.indices.dtype}) do not match queries "
                f"({tuple(q.shape)}, {q.dtype}), keys ({tuple(k.shape)}, {k.dtype}) or values "
                f"({tuple(v.shape)}, {v.dtype}). Pass int32 or int64 indices of shape "
                "(batch, seq_len, num_kv_heads, num_blocks) on the device of the queries."
            )
        group = q.size(2) // k.size(2)
        pos = torch.arange(q.size(1), device=q.device, dtype=torch.int32)
        first = None if varlen is None else varlen.cu_seqlens[varlen.segment_ids(q.size(1))]

        block_backward = (
            self.routed
            and varlen is None
            and self.indices.size(-1) > 0
            and window == AttentionWindow(None, 0)
            and torch.is_grad_enabled()
            and supports_block_backward(q, k, v, self.size)
        )

        def apply(head: int) -> torch.Tensor:
            query = q[:, :, head * group : (head + 1) * group]
            keys = k[:, :, head : head + 1]
            values = v[:, :, head : head + 1]
            ids = self.tokens(head, 0, q.size(1))
            if block_backward:
                return block_attention(query, keys, values, ids, self.indices[:, :, head], scale)
            if first is not None:
                ids.masked_fill_(ids < first[:, None], -1)
            if window != AttentionWindow(None, 0):
                ids.masked_fill_(~window.sees(pos[:, None] - ids), -1)
            return IndexedKeys(ids, None).attend(query, keys, values, scale)

        outputs = [
            checkpoint(apply, g, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled() and not block_backward
            else apply(g)
            for g in range(k.size(2))
        ]
        return torch.cat(outputs, 2)
