from dataclasses import dataclass

import torch
from torch import nn

from ...late_init import ModuleLateInit
from ...normalization import RMSNorm
from ...positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from ..multi_head_latent import LowRankProjection


@dataclass(frozen=True)
class LatentProjectionOutput:
    """Projected states returned by ``LatentAttentionProjections``.

    Attributes:
        query: Rotated query states (expanded or KV-absorbed). Shape: ``(batch, seq_len, num_heads, qk_dim)``.
        key: Rotated key states (expanded or shared latent). Shape: ``(batch, seq_len, kv_heads, qk_dim)``.
        value: Value states (expanded or shared latent). Shape: ``(batch, seq_len, kv_heads, v_dim)``.
        query_latent: Normalized query bottleneck when ``q_lora_rank`` is set, otherwise ``hidden_states``.
        value_up_weight: Per-head value up-projection weights ``(num_heads, v_head_dim, kv_lora_rank)``
            when KV absorption is active, otherwise ``None``.
    """

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    query_latent: torch.Tensor
    value_up_weight: torch.Tensor | None = None


class GroupedQueryProjections(nn.Module, ModuleLateInit):
    """Q, K and V projections with optional QK RMSNorm and RoPE for grouped-query attention."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        qk_norm_eps: float | None,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        qk_norm_zero_centered: bool = False,
    ) -> None:
        """Constructs the ``GroupedQueryProjections`` object.

        Args:
            hidden_size: Hidden size.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads.
            head_dim: Dimensionality of a single attention head.
            qk_norm_eps: Epsilon for optional Q and K RMSNorm. If ``None``, normalization is disabled.
            rope_style: Rotary embedding layout style.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            qk_norm_zero_centered: If ``True``, uses zero-centered weights for Q and K RMSNorm.

        Raises:
            ValueError: If dimensions are non-positive, heads are not divisible, or ``rope_dim`` is invalid.
        """
        super().__init__()
        if min(hidden_size, num_attention_heads, num_key_value_heads, head_dim) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_attention_heads ({num_attention_heads}), "
                f"num_key_value_heads ({num_key_value_heads}) and head_dim ({head_dim}) must be positive."
            )
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})."
            )
        if rope_dim is not None and not 0 < rope_dim <= head_dim:
            raise ValueError(f"rope_dim ({rope_dim}) must be in (0, head_dim ({head_dim})].")

        self._head_dim = head_dim
        self._rope_dim = rope_dim
        self._nope_dim = head_dim - rope_dim if rope_dim is not None else 0

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)

        self.q_norm: RMSNorm | None
        self.k_norm: RMSNorm | None
        if qk_norm_eps is not None:
            self.q_norm = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
            self.k_norm = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    def _apply_rope(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_dim is not None:
            q_rope, q_nope = query_states.split([self._rope_dim, self._nope_dim], dim=-1)
            k_rope, k_nope = key_states.split([self._rope_dim, self._nope_dim], dim=-1)
            q_rope, k_rope = self.rope(q_rope, k_rope, cos, sin)
            return torch.cat([q_rope, q_nope], dim=-1), torch.cat([k_rope, k_nope], dim=-1)
        return self.rope(query_states, key_states, cos, sin)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects hidden states to rotated queries, rotated keys and values.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` rotary embeddings.

        Returns:
            Tuple ``(query, key, value)`` with shapes ``(batch, seq_len, num_heads, head_dim)`` for
            queries and ``(batch, seq_len, num_kv_heads, head_dim)`` for keys and values.
        """
        hidden_shape = (*hidden_states.shape[:-1], -1, self._head_dim)
        q = self.q_proj(hidden_states).view(hidden_shape)
        if self.q_norm is not None:
            q = self.q_norm(q)

        k = self.k_proj(hidden_states).view(hidden_shape)
        if self.k_norm is not None:
            k = self.k_norm(k)

        v = self.v_proj(hidden_states).view(hidden_shape)
        cos, sin = position_embeddings
        q, k = self._apply_rope(q, k, cos.to(q.dtype), sin.to(q.dtype))
        return q, k, v

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
        if self.k_norm is not None:
            self.k_norm.reset_parameters()


class LatentAttentionProjections(nn.Module, ModuleLateInit):
    """Multi-head latent attention Q and KV projections with optional KV-absorption mode."""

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
    ) -> None:
        """Constructs the ``LatentAttentionProjections`` object.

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

        Raises:
            ValueError: If any dimension is non-positive.
        """
        super().__init__()
        if min(hidden_size, num_attention_heads, qk_nope_head_dim, qk_rope_head_dim, v_head_dim, kv_lora_rank) < 1:
            raise ValueError("All MLA projection dimensions must be positive.")
        if q_lora_rank is not None and q_lora_rank < 1:
            raise ValueError(f"q_lora_rank ({q_lora_rank}) must be positive when provided.")

        self._n_heads = num_attention_heads
        self._qk_nope_head_dim = qk_nope_head_dim
        self._qk_rope_head_dim = qk_rope_head_dim
        self._qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self._v_head_dim = v_head_dim
        self._kv_lora_rank = kv_lora_rank

        self.q_proj: LowRankProjection | nn.Linear
        if q_lora_rank is not None:
            self.q_proj = LowRankProjection(
                in_features=hidden_size,
                bottleneck=q_lora_rank,
                out_features=num_attention_heads * self._qk_head_dim,
                norm_eps=qk_down_norm_eps,
            )
        else:
            self.q_proj = nn.Linear(hidden_size, num_attention_heads * self._qk_head_dim, bias=False)

        self.kv_down_proj = nn.Linear(hidden_size, kv_lora_rank + qk_rope_head_dim, bias=False)
        self.kv_down_norm = RMSNorm(kv_lora_rank, eps=qk_down_norm_eps)
        self.kv_up_proj = nn.Linear(
            kv_lora_rank,
            num_attention_heads * (qk_nope_head_dim + v_head_dim),
            bias=False,
        )
        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        absorb: bool = False,
    ) -> LatentProjectionOutput:
        """Projects hidden states to MLA queries, keys, values and the query bottleneck.

        When ``absorb`` is ``True``, the key up-projection weight is folded into the queries and
        attention operates on the shared latent KV head without expanding keys or values across heads.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` for the RoPE sub-vectors.
            absorb: Whether to absorb ``kv_up_proj`` into queries and return the shared latent KV head.

        Returns:
            A ``LatentProjectionOutput`` carrying projected states and optional value up-projection weight.

        Raises:
            TypeError: If ``absorb`` is ``True`` and ``kv_up_proj`` is not a plain ``nn.Linear``.
        """
        batch, seq_len, _ = hidden_states.shape
        if isinstance(self.q_proj, LowRankProjection):
            q_flat, query_latent = self.q_proj(hidden_states, return_latent=True)
        else:
            q_flat = self.q_proj(hidden_states)
            query_latent = hidden_states

        q = q_flat.view(batch, seq_len, self._n_heads, self._qk_head_dim)
        q_nope, q_rope = q.split([self._qk_nope_head_dim, self._qk_rope_head_dim], dim=-1)

        cos = position_embeddings[0].to(q.dtype)
        sin = position_embeddings[1].to(q.dtype)
        q_rope = self.rope.rotate(q_rope, cos, sin)

        kv = self.kv_down_proj(hidden_states)
        c_kv, k_rope = kv.split([self._kv_lora_rank, self._qk_rope_head_dim], dim=-1)
        c_kv = self.kv_down_norm(c_kv)
        k_rope = self.rope.rotate(k_rope.unsqueeze(2), cos, sin)

        if absorb:
            if type(self.kv_up_proj) is not nn.Linear:
                raise TypeError(
                    f"absorb_kv_projection requires kv_up_proj to be a plain nn.Linear, "
                    f"got {type(self.kv_up_proj).__name__}."
                )
            weights = self.kv_up_proj.weight.unflatten(0, (self._n_heads, self._qk_nope_head_dim + self._v_head_dim))
            w_k, w_v = weights.split([self._qk_nope_head_dim, self._v_head_dim], dim=1)
            q_latent_head = torch.einsum("bshd,hdr->bshr", q_nope, w_k.to(q_nope.dtype))
            latent_q = torch.cat([q_latent_head, q_rope], dim=-1)
            shared_k = torch.cat([c_kv.unsqueeze(2), k_rope], dim=-1)
            shared_v = shared_k[..., : self._kv_lora_rank]
            return LatentProjectionOutput(
                query=latent_q,
                key=shared_k,
                value=shared_v,
                query_latent=query_latent,
                value_up_weight=w_v,
            )

        q_full = torch.cat([q_nope, q_rope], dim=-1)
        kv_expanded = self.kv_up_proj(c_kv).view(
            batch, seq_len, self._n_heads, self._qk_nope_head_dim + self._v_head_dim
        )
        k_nope, v = kv_expanded.split([self._qk_nope_head_dim, self._v_head_dim], dim=-1)
        k_full = torch.cat([k_nope, k_rope.expand(-1, -1, self._n_heads, -1)], dim=-1)
        return LatentProjectionOutput(
            query=q_full,
            key=k_full,
            value=v,
            query_latent=query_latent,
            value_up_weight=None,
        )

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.kv_down_proj.reset_parameters()
        self.kv_down_norm.reset_parameters()
        self.kv_up_proj.reset_parameters()
