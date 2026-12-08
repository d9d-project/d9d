from contextlib import nullcontext

import torch
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.dsa.attention import TeacherScores
from d9d_kernel.qsa.kl import SelectedBlockKL
from torch import nn

from ...late_init import ModuleLateInit
from ...positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from ..grouped_query import GroupedQueryAttention
from ..sdpa import AttentionWindow
from ..selected import Microblocks, detached_projections
from ..types import VarlenMetadata
from .loss import block_kl, dense_block_kl


class QwenSparseAttention(nn.Module, ModuleLateInit):
    """The gated grouped-query attention over selected four-token blocks and the current causal tail."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rope_style: RotaryEmbeddingStyle,
        *,
        rope_dim: int = 64,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        token_budget: int = 2048,
        qk_norm_eps: float | None = None,
        index_norm_eps: float = 1e-6,
        enable_output_gate: bool = True,
    ) -> None:
        """Constructs the ``QwenSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads.
            head_dim: Dimension of a single attention head.
            rope_style: Rotary embedding layout style alignment.
            rope_dim: Dimension of the RoPE sub-vector of the attention and indexer heads. It must be even and must
                not exceed ``head_dim`` or ``index_head_dim``.
            index_n_heads: Number of indexer heads.
            index_head_dim: Per-head dimension of the index queries and pooled keys.
            token_budget: Number of tokens in the four-token blocks that each query selects. It must be a positive
                multiple of 4.
            qk_norm_eps: Epsilon for the RMSNorm applied to the attention Q and K. If ``None``, normalization is
                disabled.
            index_norm_eps: Epsilon for the RMSNorm applied to the index queries and pooled keys.
            enable_output_gate: If ``True``, enables sigmoid output gating.

        Raises:
            ValueError: If ``token_budget`` is not a positive multiple of 4, an indexer dimension is not positive, or
                ``rope_dim`` is odd or too wide.
        """
        super().__init__()
        if token_budget <= 0 or token_budget % 4:
            raise ValueError(f"token_budget ({token_budget}) must be a positive multiple of 4.")
        if (
            min(index_n_heads, index_head_dim) <= 0
            or not 0 <= rope_dim <= min(index_head_dim, head_dim)
            or rope_dim % 2
        ):
            raise ValueError(
                f"index_n_heads ({index_n_heads}) and index_head_dim ({index_head_dim}) must be positive, and "
                f"rope_dim ({rope_dim}) must be even and must not exceed index_head_dim ({index_head_dim}) or "
                f"head_dim ({head_dim})."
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
            enable_output_gate,
        )
        self.index_q_proj = nn.Linear(hidden_size, index_n_heads * index_head_dim, bias=False)
        self.index_k_proj = nn.Linear(hidden_size, index_head_dim, bias=False)
        self.index_q_norm = nn.RMSNorm(index_head_dim, eps=index_norm_eps)
        self.index_k_norm = nn.RMSNorm(index_head_dim, eps=index_norm_eps)
        self.rope = RotaryEmbeddingApplicator(rope_style)
        self._width = index_head_dim
        self._rope_dim = rope_dim
        self._count = token_budget // 4

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self._rope_dim == 0:
            return x
        return self.rope.rotate(x, cos.to(x.dtype), sin.to(x.dtype))

    def _project_index(
        self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], layout: Microblocks
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = rope
        q = self.index_q_norm(self.index_q_proj(x).unflatten(-1, (-1, self._width)))
        k = self.index_k_proj(x)
        members = layout.starts[:, None] + torch.arange(4, device=x.device)
        pooled = self.index_k_norm(k[:, members.long()].float().mean(2).to(k.dtype)).unsqueeze(2)
        return self._rotate(q, cos, sin).contiguous(), self._rotate(
            pooled, cos[:, layout.starts.long()], sin[:, layout.starts.long()]
        ).squeeze(2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes QSA and optionally distills its indexer over the selected complete blocks.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.
                Each tensor shape: ``(batch, seq_len, rope_dim)``.
            varlen: Document boundaries of a packed row. If ``None``, each row is one document.
            return_indexer_loss: If ``True``, also returns the auxiliary KL of the indexer over the selected
                complete blocks.
            indexer_warmup: If ``True``, returns only the dense warm-up KL over all complete blocks.

        Returns:
            The attention output and, when requested, the mean auxiliary KL. With ``indexer_warmup``, only the
            warm-up KL. Output shape: ``(batch, seq_len, hidden_size)``.
        """
        layout = Microblocks.build(hidden_states.size(1), hidden_states.device, varlen)
        with nullcontext() if return_indexer_loss or indexer_warmup else detached_projections(hidden_states.device):
            cos, sin = position_embeddings
            q, k = self._project_index(hidden_states.detach(), (cos.detach(), sin.detach()), layout)
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                tq, tk = self.attention.project_query_key_value(hidden_states, position_embeddings)[:2]
            return dense_block_kl(q, k, tq, tk, self.attention.scaling, varlen)
        blocks = layout.select(q, k, self._count)
        ids = layout.tokens(blocks, 0)
        recorder = (
            SelectedBlockKL(q, k, blocks, ids, self.attention.scaling)
            if return_indexer_loss
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and q.size(2) <= 64
            and q.size(-1) <= 256
            and blocks.size(-1) == 512
            else None
        )
        observer = TeacherScores(recorder, q.size(2) * blocks.size(-1)) if recorder is not None else None
        mask = IndexedKeys(ids, None, block_size=4, consume_scores=observer)
        del recorder
        # The routed blocks and tails lie in each query's document, so the attention takes no segments.
        if return_indexer_loss:
            out, tq, tk = self.attention(
                hidden_states, position_embeddings, None, attention_mask=mask, return_query_key=True
            )
            captured = observer.loss(tq, tk) if observer is not None else None
            return out, captured if captured is not None else block_kl(
                q, k, tq.detach(), tk.detach(), blocks, ids, self.attention.scaling
            )
        return self.attention(hidden_states, position_embeddings, None, attention_mask=mask)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Returns the dense warm-up KL over all complete blocks in each query's causal segment."""
        return self(hidden_states, position_embeddings, varlen, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Initializes attention, index projections and normalization weights."""
        self.attention.reset_parameters()
        self.index_q_proj.reset_parameters()
        self.index_k_proj.reset_parameters()
        self.index_q_norm.reset_parameters()
        self.index_k_norm.reset_parameters()
