from contextlib import nullcontext
from itertools import pairwise
from typing import cast

import torch
from d9d_kernel.dsa.selected_scores import selected_dots, supports_selected_dots
from d9d_kernel.msa import select_blocks
from d9d_kernel.msa.scores import block_index_scores
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..late_init import ModuleLateInit
from ..positional import RotaryEmbeddingStyle
from .grouped_query import GroupedQueryAttention
from .minimax_blocks import MiniMaxBlocks
from .sdpa import AttentionWindow
from .selected import detached_projections, query_key_dots
from .types import VarlenMetadata


class MiniMaxSparseAttention(nn.Module, ModuleLateInit):
    """The grouped-query attention with MiniMax per-KV-group routing and a forced local block."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rope_style: RotaryEmbeddingStyle,
        *,
        index_head_dim: int = 128,
        block_size: int = 128,
        num_blocks: int = 16,
        rope_dim: int | None = None,
        qk_norm_eps: float | None = None,
    ) -> None:
        """Constructs the ``MiniMaxSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads. The indexer routes each KV group separately.
            head_dim: Dimension of a single attention head.
            rope_style: Rotary embedding layout style alignment.
            index_head_dim: Per-head dimension of the index queries and keys. Each KV group has one index query head.
            block_size: Number of tokens in a block.
            num_blocks: Number of blocks each query attends to, including its own causal block. Documents of at most
                ``block_size * num_blocks`` tokens use dense attention.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            qk_norm_eps: Epsilon for the RMSNorm applied to Q and K. If ``None``, normalization is disabled.

        Raises:
            ValueError: If ``block_size``, ``num_blocks`` or ``index_head_dim`` is not positive.
        """
        super().__init__()
        if min(block_size, num_blocks, index_head_dim) < 1:
            raise ValueError(
                f"block_size ({block_size}), num_blocks ({num_blocks}) and index_head_dim ({index_head_dim}) "
                "must be positive."
            )
        self.attention = GroupedQueryAttention(
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            qk_norm_eps,
            AttentionWindow(None, 0),
            rope_style,
            rope_dim,
        )
        self.index_q_proj = nn.Linear(hidden_size, num_key_value_heads * index_head_dim, bias=False)
        self.index_k_proj = nn.Linear(hidden_size, index_head_dim, bias=False)
        self._block = block_size
        self._count = num_blocks
        self._dim = index_head_dim

    def _group_kl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        iq: torch.Tensor,
        ik: torch.Tensor,
        blocks: MiniMaxBlocks | None,
        group: int,
    ) -> torch.Tensor:
        b, s, h, d = q.shape
        pos = torch.arange(s, device=q.device, dtype=torch.int32)
        per_key = (
            h if blocks is None or (supports_selected_dots(q) and supports_selected_dots(iq)) else max(h, d, self._dim)
        )
        width = s if blocks is None else blocks.indices.size(-1) * blocks.size
        large_tiles = (
            blocks is not None
            and q.dtype == iq.dtype == torch.bfloat16
            and h == 4
            and d == self._dim == 128
            and supports_selected_dots(q)
            and supports_selected_dots(iq)
            and torch.cuda.get_device_capability(q.device) == (9, 0)
        )
        step = max(1, (1 << (26 if large_tiles else 22)) // max(1, b * width * per_key))
        total = iq.new_zeros((), dtype=torch.float32)

        @torch.autocast(q.device.type, enabled=False)
        def loss_chunk(start: int, end: int) -> torch.Tensor:
            if blocks is None:
                mask = pos[:end] > pos[start:end, None]
                teacher = query_key_dots(q[:, start:end].flatten(1, 2), k[:, :end, 0]).unflatten(1, (end - start, h))
                student = query_key_dots(iq[:, start:end, 0], ik[:, :end])
            else:
                ids = blocks.tokens(group, start, end)
                mask = ids < 0
                teacher = selected_dots(q[:, start:end], k, ids)
                student = block_index_scores(iq[:, start:end], ik, ids, blocks.size)
            target = (teacher * self.attention.scaling).masked_fill(mask.unsqueeze(-2), -torch.inf).softmax(-1).mean(2)
            logp = (student * self._dim**-0.5).masked_fill(mask, -torch.inf).log_softmax(-1)
            return (torch.special.xlogy(target, target) - target * logp.masked_fill(target == 0, 0.0)).sum()

        for start in range(0, s, step):
            total = total + cast(
                torch.Tensor,
                checkpoint(loss_chunk, start, min(s, start + step), use_reentrant=False, preserve_rng_state=False),
            )
        return total

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes MSA independently for every packed document.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.
                Each tensor shape: ``(batch, seq_len, rope_dim)``.
            varlen: Document boundaries of a packed row. If ``None``, each row is one document.
            return_indexer_loss: If ``True``, also returns the auxiliary KL of the indexer.
            indexer_warmup: If ``True``, attends densely and returns the full-history KL.

        Returns:
            The attention output, optionally paired with the KL. Warm-up returns the dense output and the
            full-history KL. Output shape: ``(batch, seq_len, hidden_size)``.
        """
        x = hidden_states
        b, n = x.shape[:2]
        cuts = [0, n] if varlen is None else varlen.cu_seqlens.tolist()
        with_loss = return_indexer_loss or indexer_warmup
        longest = n if varlen is None else varlen.max_seqlen
        sparse = not indexer_warmup and longest > self._block * self._count
        mask: MiniMaxBlocks | torch.Tensor | None = None if sparse else x.new_ones((), dtype=torch.bool)
        # Independently sharded projections must run on every rank, including packs that need no scores.
        index_input = x.detach() if sparse or with_loss else x[:, :0].detach()
        with nullcontext() if with_loss else detached_projections(x.device):
            iq = self.index_q_proj(index_input).unflatten(-1, (-1, self._dim))
            ik = self.index_k_proj(index_input)
        if not sparse and not with_loss:
            return self.attention(x, position_embeddings, varlen, attention_mask=mask)
        local = []
        if sparse:
            packed = []
            width = min(self._count, (longest + self._block - 1) // self._block)
            for start, end in pairwise(cuts):
                ids = select_blocks(iq[:, start:end], ik[:, start:end], self._block, self._count)
                starts = ids * self._block
                local.append(MiniMaxBlocks(starts, self._block))
                absolute = (starts + start).masked_fill(ids < 0, -1)
                packed.append(torch.nn.functional.pad(absolute, (0, width - ids.size(-1)), value=-1))
            if packed:
                mask = MiniMaxBlocks(torch.cat(packed, 1), self._block, routed=True)
        y, q, k = self.attention(x, position_embeddings, varlen, attention_mask=mask, return_query_key=True)
        if not with_loss:
            return y
        ik = ik.float()
        total = iq.flatten()[:0].float().sum()
        size = q.size(2) // k.size(2)
        for seg, (start, end) in enumerate(pairwise(cuts)):
            if end > start:
                for head in range(k.size(2)):
                    total = total + self._group_kl(
                        q[:, start:end, head * size : (head + 1) * size].detach(),
                        k[:, start:end, head : head + 1].detach(),
                        iq[:, start:end, head : head + 1],
                        ik[:, start:end],
                        local[seg] if sparse else None,
                        head,
                    )
        return y, total / max(1, b * n * k.size(2))

    def reset_parameters(self) -> None:
        """Initializes the main projections and the two indexer projections."""
        self.attention.reset_parameters()
        self.index_q_proj.reset_parameters()
        self.index_k_proj.reset_parameters()
