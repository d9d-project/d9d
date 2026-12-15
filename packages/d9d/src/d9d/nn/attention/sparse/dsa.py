from typing import Literal, overload

import torch
from torch import nn

from ...late_init import ModuleLateInit
from ...positional import RotaryEmbeddingStyle
from ..sdpa.backend import AnySdpaBackendConfig, SdpaBackend, build_sdpa_backend
from ..types import VarlenMetadata
from .attend import detached_projections, sparse_attend
from .kpool import KPoolIndexer
from .lightning_indexer import LightningIndexer
from .projections import GroupedQueryProjections, LatentAttentionProjections
from .types import IndexRouting, SparseAttentionOutput, SparseIndexer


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
        index_kpool: int = 1,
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
            index_kpool: Key pooling factor for the default indexer: ``1`` for ``LightningIndexer`` or
                ``4`` for ``KPoolIndexer``. Ignored if ``indexer`` is provided.
            indexer: Optional custom ``SparseIndexer`` replacing the default indexer.

        Raises:
            ValueError: If ``index_kpool`` is not 1 or 4 when ``indexer`` is ``None``.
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
        if indexer is not None:
            self.indexer: SparseIndexer = indexer
        elif index_kpool == 1:
            self.indexer = LightningIndexer(
                hidden_size=hidden_size,
                num_heads=index_n_heads,
                head_dim=index_head_dim,
                top_k=index_top_k,
                rope_style=rope_style,
                rope_dim=qk_rope_head_dim,
                query_width=q_lora_rank,
            )
        elif index_kpool == 4:
            self.indexer = KPoolIndexer(
                hidden_size=hidden_size,
                num_heads=index_n_heads,
                head_dim=index_head_dim,
                top_k=index_top_k,
                query_width=q_lora_rank,
            )
        else:
            raise ValueError(f"index_kpool ({index_kpool}) must be 1 or 4.")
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
        return_routing: bool = False,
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
        return_routing: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[True],
        return_routing: Literal[True],
    ) -> tuple[torch.Tensor, IndexRouting]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
        return_routing: bool = False,
    ) -> SparseAttentionOutput | torch.Tensor | tuple[torch.Tensor, IndexRouting]:
        """Computes sparse Multi-Head Latent Attention.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the auxiliary indexer KL distillation loss.
            indexer_warmup: If ``True``, skips sparse attention and returns only the full-history
                dense indexer KL loss (also accessible via ``indexer_loss()``).
            return_routing: If ``True``, attaches an ``IndexRouting`` payload for downstream
                ``SharedMultiHeadLatentSparseAttention`` layers.

        Returns:
            ``SparseAttentionOutput`` (with ``routing`` populated when ``return_routing`` is ``True``),
            or the warm-up scalar loss (or ``(loss, routing)``) when ``indexer_warmup`` is ``True``.
        """
        batch, seq, _ = hidden_states.shape
        x_det = hidden_states.detach()
        rope_det = (position_embeddings[0].detach(), position_embeddings[1].detach())
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                proj = self.projections(hidden_states, position_embeddings, absorb=False)
            raw = self.indexer.route(x_det, proj.query_latent, rope_det, varlen, need_state=True, select=False)
            routing = IndexRouting(
                indices=raw.indices,
                state=raw.state,
                is_warmup=True,
                shape=(batch, seq),
                packed=varlen is not None,
                loss_fn=self.indexer.compute_loss,
            )
            kl = self.indexer.compute_loss(routing, proj.query, proj.key, self._scaling, varlen)
            return (kl, routing) if return_routing else kl

        history = seq if varlen is None else varlen.max_seqlen
        absorb = self._absorb_kv_projection and self.indexer.top_k < history

        proj = self.projections(hidden_states, position_embeddings, absorb=absorb)
        raw = self.indexer.route(x_det, proj.query_latent.detach(), rope_det, varlen, need_state=return_indexer_loss)
        routing = IndexRouting(
            indices=raw.indices,
            state=raw.state,
            is_warmup=False,
            shape=(batch, seq),
            packed=varlen is not None,
            loss_fn=self.indexer.compute_loss if return_indexer_loss else None,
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
        return SparseAttentionOutput(output=output, indexer_loss=loss, routing=routing if return_routing else None)

    @overload
    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_routing: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_routing: Literal[True],
    ) -> tuple[torch.Tensor, IndexRouting]: ...

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_routing: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, IndexRouting]:
        """Computes the full-history dense KL distillation loss for indexer warm-up.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_routing: If ``True``, also returns ``IndexRouting`` for downstream shared layers.

        Returns:
            Scalar fp32 KL divergence, or ``(loss, routing)`` when ``return_routing`` is ``True``.
        """
        return self(hidden_states, position_embeddings, varlen, indexer_warmup=True, return_routing=return_routing)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.indexer.reset_parameters()
        self.o_proj.reset_parameters()


class SharedMultiHeadLatentSparseAttention(nn.Module, ModuleLateInit):
    """Sparse MLA consumer that reuses key selection and indexer state from an earlier layer.

    Used in IndexCache-style cross-layer index sharing. The layer owns only its attention projections
    and output projection; when ``return_indexer_loss=True`` or during warm-up, gradients from its
    distillation loss flow back into the producing layer's indexer.
    """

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
        rope_style: RotaryEmbeddingStyle,
        sdpa_backend: AnySdpaBackendConfig | None = None,
        *,
        absorb_kv_projection: bool = False,
    ) -> None:
        """Constructs the ``SharedMultiHeadLatentSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of attention heads.
            qk_nope_head_dim: Content (no-RoPE) head dimension for Q and K.
            qk_rope_head_dim: RoPE head dimension for Q and K.
            v_head_dim: Value head dimension.
            kv_lora_rank: Rank of the compressed KV latent.
            q_lora_rank: Rank of the Q low-rank path, or ``None`` for direct Q projection.
            qk_down_norm_eps: Epsilon for the latent RMSNorm layers.
            rope_style: Rotary embedding layout style.
            sdpa_backend: Configuration for the dense SDPA backend.
            absorb_kv_projection: If ``True``, absorbs ``kv_up_proj`` into queries on sparse paths.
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
        self.o_proj = nn.Linear(num_attention_heads * v_head_dim, hidden_size, bias=False)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    def _validate_routing(
        self,
        routing: IndexRouting,
        batch: int,
        seq: int,
        varlen: VarlenMetadata | None,
        *,
        need_loss: bool,
        indexer_warmup: bool,
    ) -> None:
        if routing.is_warmup != indexer_warmup:
            raise ValueError(
                f"Producer (is_warmup={routing.is_warmup}) and consumer (indexer_warmup={indexer_warmup}) "
                "must use the same warm-up mode."
            )
        if routing.shape is not None and routing.shape != (batch, seq):
            raise ValueError(
                f"routing shape ({routing.shape}) does not match hidden_states batch/seq ({(batch, seq)})."
            )
        if routing.packed != (varlen is not None):
            raise ValueError(f"routing packed mode ({routing.packed}) does not match varlen ({varlen is not None}).")
        if need_loss and (routing.state is None or routing.loss_fn is None):
            raise ValueError(
                "routing does not carry differentiable indexer state. "
                "Request return_indexer_loss=True (or warm-up) on the producing layer."
            )

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        routing: IndexRouting,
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
        routing: IndexRouting,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[True],
    ) -> torch.Tensor: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        routing: IndexRouting,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> SparseAttentionOutput | torch.Tensor:
        """Computes sparse MLA using key routing produced by an earlier layer.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            routing: ``IndexRouting`` returned by the producing ``MultiHeadLatentSparseAttention`` layer.
            return_indexer_loss: If ``True``, computes the KL distillation loss into the producer's indexer.
            indexer_warmup: If ``True``, returns only the dense warm-up KL loss.

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``, or the scalar
            fp32 warm-up loss when ``indexer_warmup`` is ``True``.

        Raises:
            ValueError: If ``routing`` does not match the consumer's batch/seq shape, packed mode,
                warm-up mode or required indexer state.
        """
        batch, seq, _ = hidden_states.shape
        self._validate_routing(
            routing,
            batch,
            seq,
            varlen,
            need_loss=return_indexer_loss or indexer_warmup,
            indexer_warmup=indexer_warmup,
        )
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                proj = self.projections(hidden_states, position_embeddings, absorb=False)
            return routing.compute_loss(proj.query, proj.key, self._scaling, varlen)

        absorb = self._absorb_kv_projection and routing.indices is not None
        proj = self.projections(hidden_states, position_embeddings, absorb=absorb)
        attn = sparse_attend(proj.query, proj.key, proj.value, routing.indices, varlen, self._scaling, self.kernel)
        if proj.value_up_weight is not None:
            attn = torch.einsum("bshr,hvr->bshv", attn, proj.value_up_weight.to(attn.dtype))
        output = self.o_proj(attn.flatten(2))

        loss = (
            routing.compute_loss(proj.query.detach(), proj.key.detach(), self._scaling, varlen)
            if return_indexer_loss
            else None
        )
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        routing: IndexRouting,
    ) -> torch.Tensor:
        """Computes dense warm-up KL distillation into the producer's indexer.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            routing: Warm-up ``IndexRouting`` returned by the producer's ``indexer_loss(..., return_routing=True)``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.
        """
        return self(hidden_states, position_embeddings, varlen, routing=routing, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.o_proj.reset_parameters()
