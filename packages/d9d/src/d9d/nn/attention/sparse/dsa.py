from typing import Literal, overload

import torch
from torch import nn

from ...late_init import ModuleLateInit
from ...positional import RotaryEmbeddingStyle
from ..sdpa.backend import AnySdpaBackendConfig, SdpaBackend, build_sdpa_backend
from ..types import VarlenMetadata
from .attend import detached_projections, sparse_attend
from .lightning_indexer import LightningIndexer
from .projections import GroupedQueryProjections, LatentAttentionProjections
from .types import SparseAttentionOutput, SparseIndexer


class GroupedQuerySparseAttention(nn.Module, ModuleLateInit):
    """DeepSeek Sparse Attention (DSA) layer with grouped-query attention and a lightning indexer."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        index_n_heads: int,
        index_head_dim: int,
        index_top_k: int,
        qk_norm_eps: float | None,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        enable_output_gate: bool = False,
        qk_norm_zero_centered: bool = False,
        sdpa_backend: AnySdpaBackendConfig | None = None,
    ) -> None:
        """Constructs the ``GroupedQuerySparseAttention`` object.

        Args:
            hidden_size: Hidden size.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads.
            head_dim: Dimensionality of a single attention head.
            index_n_heads: Number of lightning-indexer heads.
            index_head_dim: Per-head dimension of the lightning indexer.
            index_top_k: Number of causal tokens selected per query.
            qk_norm_eps: Epsilon for optional Q and K RMSNorm. If ``None``, normalization is disabled.
            rope_style: Rotary embedding layout style.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            enable_output_gate: If ``True``, enables sigmoid output gating.
            qk_norm_zero_centered: If ``True``, uses zero-centered weights for Q and K RMSNorm.
            sdpa_backend: Configuration for the dense SDPA backend used when ``index_top_k`` covers the sequence.
        """
        super().__init__()
        self._scaling = head_dim**-0.5
        self.projections = GroupedQueryProjections(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_norm_eps=qk_norm_eps,
            rope_style=rope_style,
            rope_dim=rope_dim,
            qk_norm_zero_centered=qk_norm_zero_centered,
        )
        self.indexer = LightningIndexer(
            hidden_size=hidden_size,
            num_heads=index_n_heads,
            head_dim=index_head_dim,
            top_k=index_top_k,
            rope_style=rope_style,
            rope_dim=head_dim if rope_dim is None else rope_dim,
        )
        self.gate_proj: nn.Linear | None = (
            nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False) if enable_output_gate else None
        )
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[False] = False,
    ) -> SparseAttentionOutput: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[True],
    ) -> torch.Tensor: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> SparseAttentionOutput | torch.Tensor:
        """Computes sparse grouped-query attention over the keys chosen by the lightning indexer.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the auxiliary indexer KL distillation loss.
            indexer_warmup: If ``True``, skips sparse attention and returns only the full-history
                dense indexer KL loss (also accessible via ``indexer_loss()``).

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``, or the scalar
            fp32 warm-up loss when ``indexer_warmup`` is ``True``.
        """
        x_det = hidden_states.detach()
        rope_det = (position_embeddings[0].detach(), position_embeddings[1].detach())
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                q, k, _ = self.projections(hidden_states, position_embeddings)
            routing = self.indexer.route(x_det, x_det, rope_det, varlen, need_state=True, select=False)
            return self.indexer.compute_loss(routing, q, k, self._scaling, varlen)

        routing = self.indexer.route(x_det, x_det, rope_det, varlen, need_state=return_indexer_loss)

        q, k, v = self.projections(hidden_states, position_embeddings)
        attn = sparse_attend(q, k, v, routing.indices, varlen, self._scaling, self.kernel).flatten(2)
        if self.gate_proj is not None:
            attn = attn * torch.sigmoid(self.gate_proj(hidden_states))
        output = self.o_proj(attn)

        loss = (
            self.indexer.compute_loss(routing, q.detach(), k.detach(), self._scaling, varlen)
            if return_indexer_loss
            else None
        )
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes the full-history dense KL distillation loss for indexer warm-up.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.
        """
        return self(hidden_states, position_embeddings, varlen, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.indexer.reset_parameters()
        if self.gate_proj is not None:
            self.gate_proj.reset_parameters()
        self.o_proj.reset_parameters()


class MultiHeadLatentSparseAttention(nn.Module, ModuleLateInit):
    """DeepSeek Sparse Attention (DSA) layer with Multi-Head Latent Attention (MLA)."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        q_lora_rank: int | None,
        qk_down_norm_eps: float,
        index_n_heads: int,
        index_head_dim: int,
        index_top_k: int,
        rope_style: RotaryEmbeddingStyle,
        sdpa_backend: AnySdpaBackendConfig | None = None,
        *,
        absorb_kv_projection: bool = False,
        indexer: SparseIndexer | None = None,
    ) -> None:
        """Constructs the ``MultiHeadLatentSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of attention heads.
            qk_nope_head_dim: Content (no-RoPE) head dimension for Q and K.
            qk_rope_head_dim: RoPE head dimension for Q and K.
            v_head_dim: Value head dimension.
            kv_lora_rank: Rank of the compressed KV latent.
            q_lora_rank: Rank of the Q low-rank path, or ``None`` for direct Q projection.
            qk_down_norm_eps: Epsilon for the latent RMSNorm layers.
            index_n_heads: Number of indexer heads (ignored if a custom ``indexer`` is passed).
            index_head_dim: Per-head indexer dimension (ignored if a custom ``indexer`` is passed).
            index_top_k: Number of causal tokens selected per query (ignored if a custom ``indexer`` is passed).
            rope_style: Rotary embedding layout style.
            sdpa_backend: Configuration for the dense SDPA backend.
            absorb_kv_projection: If ``True``, absorbs ``kv_up_proj`` into queries on sparse paths so
                attention and teacher KL operate directly on the shared KV latent.
            indexer: Optional custom ``SparseIndexer`` replacing the default ``LightningIndexer``.
        """
        super().__init__()
        self._scaling = (qk_nope_head_dim + qk_rope_head_dim) ** -0.5
        self._absorb_kv_projection = absorb_kv_projection
        self.projections = LatentAttentionProjections(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_lora_rank=kv_lora_rank,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=qk_down_norm_eps,
            rope_style=rope_style,
        )
        self.indexer: SparseIndexer = (
            indexer
            if indexer is not None
            else LightningIndexer(
                hidden_size=hidden_size,
                num_heads=index_n_heads,
                head_dim=index_head_dim,
                top_k=index_top_k,
                rope_style=rope_style,
                rope_dim=qk_rope_head_dim,
                query_width=q_lora_rank,
            )
        )
        self.o_proj = nn.Linear(num_attention_heads * v_head_dim, hidden_size, bias=False)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[False] = False,
    ) -> SparseAttentionOutput: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[True],
    ) -> torch.Tensor: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> SparseAttentionOutput | torch.Tensor:
        """Computes sparse Multi-Head Latent Attention.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the auxiliary indexer KL distillation loss.
            indexer_warmup: If ``True``, skips sparse attention and returns only the full-history
                dense indexer KL loss (also accessible via ``indexer_loss()``).

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``, or the scalar
            fp32 warm-up loss when ``indexer_warmup`` is ``True``.
        """
        x_det = hidden_states.detach()
        rope_det = (position_embeddings[0].detach(), position_embeddings[1].detach())
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                proj = self.projections(hidden_states, position_embeddings, absorb=False)
            # Without a query bottleneck, query_latent is the original input even under no_grad().
            routing = self.indexer.route(
                x_det, proj.query_latent.detach(), rope_det, varlen, need_state=True, select=False
            )
            return self.indexer.compute_loss(routing, proj.query, proj.key, self._scaling, varlen)

        seq = hidden_states.shape[1]
        history = seq if varlen is None else varlen.max_seqlen
        absorb = self._absorb_kv_projection and self.indexer.top_k < history

        proj = self.projections(hidden_states, position_embeddings, absorb=absorb)
        routing = self.indexer.route(
            x_det, proj.query_latent.detach(), rope_det, varlen, need_state=return_indexer_loss
        )

        attn = sparse_attend(proj.query, proj.key, proj.value, routing.indices, varlen, self._scaling, self.kernel)
        if proj.value_up_weight is not None:
            attn = torch.einsum("bshr,hvr->bshv", attn, proj.value_up_weight.to(attn.dtype))
        output = self.o_proj(attn.flatten(2))

        loss = (
            self.indexer.compute_loss(routing, proj.query.detach(), proj.key.detach(), self._scaling, varlen)
            if return_indexer_loss
            else None
        )
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes the full-history dense KL distillation loss for indexer warm-up.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.
        """
        return self(hidden_states, position_embeddings, varlen, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.indexer.reset_parameters()
        self.o_proj.reset_parameters()
