from typing import Literal, overload

import torch
from d9d_kernel.dsa import IndexedKeys
from torch import nn

from ..late_init import ModuleLateInit
from ..normalization import RMSNorm
from ..positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from .sdpa import AttentionWindow, self_attention
from .sdpa.backend import AnySdpaBackendConfig, EagerSdpaBackendConfig, SdpaBackend, build_sdpa_backend
from .selected import selected_self_attention
from .types import VarlenMetadata


class LowRankProjection(nn.Module):
    """Low-rank linear projection with an intermediate normalization layer."""

    def __init__(self, in_features: int, bottleneck: int, out_features: int, norm_eps: float):
        """Constructs the ``LowRankProjection`` object.

        Args:
            in_features: Input dimensionality.
            bottleneck: Intermediate low-rank dimensionality.
            out_features: Output dimensionality.
            norm_eps: Epsilon for the intermediate RMSNorm layer.
        """
        super().__init__()
        self.down_proj = nn.Linear(in_features, bottleneck, bias=False)
        self.norm = RMSNorm(bottleneck, eps=norm_eps)
        self.up_proj = nn.Linear(bottleneck, out_features, bias=False)

    def forward(self, x: torch.Tensor, *, latent_only: bool = False) -> torch.Tensor:
        """Applies the low-rank projection to the inputs.

        Args:
            x: Input tensor. Shape: ``(..., in_features)``.
            latent_only: Return the normalized bottleneck before up-projection.

        Returns:
            Projected output tensor. Shape: ``(..., out_features)``.
        """
        latent = self.norm(self.down_proj(x))
        return latent if latent_only else self.up_proj(latent)

    def reset_parameters(self):
        """Resets module parameters."""
        self.down_proj.reset_parameters()
        self.norm.reset_parameters()
        self.up_proj.reset_parameters()


class MultiHeadLatentAttention(nn.Module, ModuleLateInit):
    """Multi-Head Latent Attention (MLA) layer from DeepSeek-V2.

    The layer runs these steps:

    1.  Projection to the query, either direct or through a low-rank bottleneck with RMSNorm.
    2.  Down-projection to a low-rank KV latent vector and a key RoPE sub-vector shared by all heads.
    3.  RMSNorm on the KV latent vector.
    4.  Up-projection of the KV latent vector into the key content (no-RoPE) and value sub-vectors.
    5.  Rotary position embedding (RoPE) on the query and key RoPE sub-vectors only.
    6.  Concatenation of the content and rotated sub-vectors into the final query and key heads.
    7.  Scaled dot-product attention with the configured SDPA backend.
    8.  Output projection.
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
        window: AttentionWindow,
        rope_style: RotaryEmbeddingStyle,
        sdpa_backend: AnySdpaBackendConfig | None = None,
        absorb_kv_projection: bool = False,
    ):
        """Constructs the ``MultiHeadLatentAttention`` object.

        Args:
            hidden_size: Hidden size.
            num_attention_heads: Number of attention heads.
            qk_nope_head_dim: Per-head dimension for the content (no-RoPE) part of Q and K.
            qk_rope_head_dim: Per-head dimension for the RoPE-rotated part of Q and K.
            v_head_dim: Per-head dimension for values.
            kv_lora_rank: Rank of the KV latent compression.
            q_lora_rank: Rank of the Q low-rank path. If ``None``, Q is projected directly.
            qk_down_norm_eps: Epsilon for the RMSNorm applied to the KV and Q latent representations.
            window: The keys of its segment that a query sees, e.g. ``AttentionWindow(None, 0)`` for causal
                attention.
            rope_style: Rotary embedding layout style.
            sdpa_backend: Configuration for the scaled dot-product attention backend. If ``None``,
                the backend is auto-detected by ``build_sdpa_backend``.
            absorb_kv_projection: With selected keys, fold the key part of ``kv_up_proj`` into each query and
                attend to the shared latent. The layer then reads ``kv_up_proj.weight`` directly, so forward hooks
                of ``kv_up_proj`` do not run.

        Raises:
            ValueError: If ``absorb_kv_projection`` is set with a window other than causal attention.
        """
        super().__init__()
        if absorb_kv_projection and window != AttentionWindow(None, 0):
            raise ValueError(f"absorb_kv_projection requires causal attention, but got window ({window}).")

        self._n_heads = num_attention_heads
        self._qk_nope_head_dim = qk_nope_head_dim
        self._qk_rope_head_dim = qk_rope_head_dim
        self._qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self._v_head_dim = v_head_dim
        self._kv_lora_rank = kv_lora_rank
        self._q_lora_rank = q_lora_rank
        self._scaling = self._qk_head_dim**-0.5
        self._window = window
        self._absorb_kv_projection = absorb_kv_projection
        self._eager_selection = isinstance(sdpa_backend, EagerSdpaBackendConfig)

        self.q_proj: LowRankProjection | nn.Linear
        if q_lora_rank is not None:
            self.q_proj = LowRankProjection(
                hidden_size, q_lora_rank, num_attention_heads * self._qk_head_dim, qk_down_norm_eps
            )
        else:
            self.q_proj = nn.Linear(hidden_size, num_attention_heads * self._qk_head_dim, bias=False)

        self.kv_down_proj = nn.Linear(
            hidden_size,
            kv_lora_rank + qk_rope_head_dim,
            bias=False,
        )
        self.kv_down_norm = RMSNorm(kv_lora_rank, eps=qk_down_norm_eps)
        self.kv_up_proj = nn.Linear(
            kv_lora_rank,
            num_attention_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
        )

        self.o_proj = nn.Linear(num_attention_heads * v_head_dim, hidden_size, bias=False)

        self.rope = RotaryEmbeddingApplicator(style=rope_style)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    @property
    def q_lora_rank(self) -> int | None:
        """Rank of the Q low-rank path, or ``None`` if Q is projected directly."""
        return self._q_lora_rank

    @property
    def scaling(self) -> float:
        """The softmax scaling factor for attention and distillation."""
        return self._scaling

    def project_query_latent(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Returns the normalized query bottleneck or the original input for direct query projection."""
        match self.q_proj:
            case LowRankProjection():
                return self.q_proj(hidden_states, latent_only=True)
            case _:
                return hidden_states

    def project_query_key_value(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects the inputs into the query, key and value states consumed by the attention kernel.

        The latent compression and RoPE are already applied to the returned states; the decoupled
        RoPE key sub-vector is shared across all heads (MQA-style), so keys carry a full head axis.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` for the RoPE sub-vectors.

        Returns:
            A tuple of query, key and value states. Shapes: ``(batch, seq_len, num_heads, qk_head_dim)``
            for the queries and keys, and ``(batch, seq_len, num_heads, v_head_dim)`` for the values.
        """
        # Expose projections as an independent FSDP forward method for dense indexer warm-up.
        return self._project_qkv(hidden_states, position_embeddings)

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, latent, k_rope, rope = self._project_latents(hidden_states, position_embeddings)
        k, v, _ = self._expand_kv(latent, k_rope, rope)
        return q, k, v

    def _project_latents(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q = self.q_proj(hidden_states).unflatten(-1, (self._n_heads, self._qk_head_dim))
        q_nope, q_rope = q.split((self._qk_nope_head_dim, self._qk_rope_head_dim), -1)
        cos, sin = (t.to(q.dtype) for t in position_embeddings)
        q_rope, _ = self.rope(q_rope, q_rope, cos, sin)
        q = torch.cat((q_nope, q_rope), -1)
        kv = self.kv_down_proj(hidden_states)
        latent, k_rope = kv.split((self._kv_lora_rank, self._qk_rope_head_dim), -1)
        return q, self.kv_down_norm(latent), k_rope.unsqueeze(2), (cos, sin)

    def _expand_kv(
        self, latent: torch.Tensor, k_rope: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        expanded = self.kv_up_proj(latent).unflatten(-1, (self._n_heads, self._qk_nope_head_dim + self._v_head_dim))
        k_nope, v = expanded.split((self._qk_nope_head_dim, self._v_head_dim), -1)
        _, k_rope = self.rope(k_rope, k_rope, *rope)
        return torch.cat((k_nope, k_rope.expand(-1, -1, self._n_heads, -1)), -1), v, k_rope

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | None = None,
        return_query_key: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | None = None,
        return_query_key: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | None = None,
        return_query_key: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes Multi-Head Latent Attention.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            varlen: Segment boundaries of a packed row.
            return_query_key: Also return the rotated queries and keys for attention distillation.
            attention_mask: Optional attention mask.
            position_embeddings: Tuple ``(cos, sin)`` for the RoPE sub-vectors.
                Each tensor shape: ``(batch, seq_len, qk_rope_head_dim)``.

        Returns:
            The attention output, optionally followed by the projected queries and keys.
            Output shape: ``(batch, seq_len, hidden_size)``.

        Raises:
            TypeError: If the layer absorbs the KV projection and ``kv_up_proj`` is not a plain ``nn.Linear``.
        """
        q, latent, k_rope, rope = self._project_latents(hidden_states, position_embeddings)
        if (
            self._absorb_kv_projection
            and isinstance(attention_mask, IndexedKeys)
            and attention_mask.bias is None
            and varlen is None
        ):
            # An adapter can replace kv_up_proj with a subclass of nn.Linear, whose weight alone misses the adapter.
            if type(self.kv_up_proj) is not nn.Linear:
                raise TypeError(
                    f"absorb_kv_projection reads the weight of a plain nn.Linear, but got kv_up_proj "
                    f"({type(self.kv_up_proj).__name__}). Build the layer with absorb_kv_projection=False."
                )
            # Absorb the key projection into each query and apply the value projection after the weighted sum.
            weights = self.kv_up_proj.weight.unflatten(0, (self._n_heads, -1))
            wk, wv = weights.split((self._qk_nope_head_dim, self._v_head_dim), 1)
            q_nope, q_rope = q.split((self._qk_nope_head_dim, self._qk_rope_head_dim), -1)
            latent_q = torch.cat((torch.einsum("bshd,hdr->bshr", q_nope, wk), q_rope), -1)
            if return_query_key:
                teacher_k, _, k_rope = self._expand_kv(latent, k_rope, rope)
            else:
                teacher_k = None
                _, k_rope = self.rope(k_rope, k_rope, *rope)
            shared = latent.unsqueeze(2)
            ids = attention_mask.indices
            positions = torch.arange(q.size(1), device=q.device, dtype=ids.dtype)[:, None]
            causal = IndexedKeys(ids.masked_fill(ids > positions, -1), None, attention_mask.block_size)
            result = causal.attend(latent_q, torch.cat((shared, k_rope), -1), self._kv_lora_rank, self._scaling)
            values = torch.einsum("bshr,hvr->bshv", result, wv).flatten(2)
            # An empty selection contributes zero even if a value projection weight is non-finite.
            values = values.masked_fill((causal.indices.amax(-1) < 0).unsqueeze(-1), 0.0)
            output = self.o_proj(values)
            return (output, q, teacher_k) if teacher_k is not None else output

        k, v, _ = self._expand_kv(latent, k_rope, rope)
        if attention_mask is None:
            out = self_attention(q, k, v, varlen, self._window, self._scaling, self.kernel)
        else:
            out = selected_self_attention(
                q, k, v, attention_mask, varlen, self._window, self._scaling, eager=self._eager_selection
            )
        output = self.o_proj(out.flatten(2))
        return (output, q, k) if return_query_key else output

    def reset_parameters(self):
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.kv_down_proj.reset_parameters()
        self.kv_down_norm.reset_parameters()
        self.kv_up_proj.reset_parameters()
        self.o_proj.reset_parameters()
