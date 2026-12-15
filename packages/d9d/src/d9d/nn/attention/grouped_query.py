from dataclasses import dataclass
from typing import Literal, overload

import torch
from torch import nn

from ..late_init import ModuleLateInit
from ..normalization import RMSNorm
from ..positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from .sdpa import AttentionWindow, self_attention
from .sdpa.backend import AnySdpaBackendConfig, SdpaBackend, build_sdpa_backend
from .types import VarlenMetadata


@dataclass(frozen=True)
class KeyValueStates:
    """Projected key and value states shared across attention layers.

    Attributes:
        key: Rotated key tensor. Shape: ``(batch, seq_len, num_kv_heads, head_dim)``.
        value: Projected value tensor. Shape: ``(batch, seq_len, num_kv_heads, head_dim)``.
    """

    key: torch.Tensor
    value: torch.Tensor


class GroupedQueryAttention(nn.Module, ModuleLateInit):
    """Grouped Query Attention (GQA) layer with RoPE and optional QK normalization.

    The layer runs these steps:

    1.  Linear projection to Q, K and V.
    2.  Optional RMSNorm on Q and K.
    3.  Rotary position embedding (RoPE).
    4.  Scaled dot-product attention with the configured SDPA backend.
    5.  Optional sigmoid output gating.
    6.  Output projection.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        qk_norm_eps: float | None,
        window: AttentionWindow,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        enable_output_gate: bool = False,
        qk_norm_zero_centered: bool = False,
        sdpa_backend: AnySdpaBackendConfig | None = None,
    ) -> None:
        """Constructs the ``GroupedQueryAttention`` object.

        Args:
            hidden_size: Hidden size.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads. If less than ``num_attention_heads``, GQA/MQA is enabled.
            head_dim: Dimensionality of a single attention head.
            qk_norm_eps: Epsilon for the RMSNorm applied to Q and K. If ``None``, normalization is disabled.
            window: The keys of its segment that a query sees, e.g. ``AttentionWindow(None, 0)`` for causal
                attention.
            rope_style: Rotary embedding layout style.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            enable_output_gate: If ``True``, enables sigmoid output gating (Qwen 3.5 style).
            qk_norm_zero_centered: If ``True``, uses zero-centered scaling weights for the optional Q and K
                RMSNorm layers (DeepSeek V3 style).
            sdpa_backend: Configuration for the scaled dot-product attention backend. If ``None``,
                the backend is auto-detected by ``build_sdpa_backend``.
        """
        super().__init__()

        self._head_dim = head_dim
        self._num_key_value_groups = num_attention_heads // num_key_value_heads
        self._scaling = head_dim**-0.5
        self._rope_dim: int | None = rope_dim
        self._nope_dim: int = head_dim - rope_dim if rope_dim is not None else 0

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)

        if enable_output_gate:
            self.gate_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        else:
            self.gate_proj = None

        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)

        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)

        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.q_norm: RMSNorm | None
        self.k_norm: RMSNorm | None

        if qk_norm_eps is not None:
            self.q_norm = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
            self.k_norm = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbeddingApplicator(style=rope_style)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)
        self._window = window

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

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        return_kv: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        return_kv: Literal[True],
    ) -> tuple[torch.Tensor, KeyValueStates]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, KeyValueStates]:
        """Computes the attention operation.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE. Shape of each:
                ``(batch, seq_len, rope_dim)`` with partial RoPE, ``(batch, seq_len, head_dim)`` otherwise.
            varlen: The segment boundaries of a concatenated row, or ``None`` if every row is one segment. With it,
                attention is block-diagonal over the segments.
            return_kv: If ``True``, also returns the rotated keys and projected values as ``KeyValueStates``
                for downstream ``SharedKeyValueAttention`` layers.

        Returns:
            The attention output tensor of shape ``(batch, seq_len, hidden_size)``, or a tuple of
            ``(output, kv_states)`` when ``return_kv`` is ``True``.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self._head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape)
        if self.q_norm is not None:
            query_states = self.q_norm(query_states)

        key_states = self.k_proj(hidden_states).view(hidden_shape)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states)

        value_states = self.v_proj(hidden_states).view(hidden_shape)

        cos, sin = position_embeddings
        query_states, key_states = self._apply_rope(
            query_states, key_states, cos.to(query_states.dtype), sin.to(query_states.dtype)
        )

        outputs = self_attention(
            query_states, key_states, value_states, varlen, self._window, self._scaling, self.kernel
        ).reshape(*input_shape, -1)

        if self.gate_proj is not None:
            outputs = outputs * torch.sigmoid(self.gate_proj(hidden_states))

        outputs = self.o_proj(outputs)
        if return_kv:
            return outputs, KeyValueStates(key=key_states, value=value_states)
        return outputs

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()

        if self.gate_proj is not None:
            self.gate_proj.reset_parameters()

        self.o_proj.reset_parameters()

        if self.q_norm is not None:
            self.q_norm.reset_parameters()

        if self.k_norm is not None:
            self.k_norm.reset_parameters()


class SharedKeyValueAttention(nn.Module, ModuleLateInit):
    """Grouped Query Attention consumer that reuses K and V states from an earlier layer.

    Used in cross-layer KV sharing architectures such as Gemma 4. The layer owns only its query,
    optional output gate and output projections; gradients flow back through ``shared_kv`` into
    the producing layer's key and value projections.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        head_dim: int,
        qk_norm_eps: float | None,
        window: AttentionWindow,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        enable_output_gate: bool = False,
        qk_norm_zero_centered: bool = False,
        sdpa_backend: AnySdpaBackendConfig | None = None,
    ) -> None:
        """Constructs the ``SharedKeyValueAttention`` object.

        Args:
            hidden_size: Hidden size.
            num_attention_heads: Number of query heads.
            head_dim: Dimensionality of a single attention head.
            qk_norm_eps: Epsilon for the RMSNorm applied to Q. If ``None``, normalization is disabled.
            window: The keys of its segment that a query sees, e.g. ``AttentionWindow(None, 0)`` for causal
                attention.
            rope_style: Rotary embedding layout style.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            enable_output_gate: If ``True``, enables sigmoid output gating.
            qk_norm_zero_centered: If ``True``, uses zero-centered scaling weights for the optional Q RMSNorm.
            sdpa_backend: Configuration for the scaled dot-product attention backend. If ``None``,
                the backend is auto-detected by ``build_sdpa_backend``.

        Raises:
            ValueError: If any dimension is non-positive or ``rope_dim`` exceeds ``head_dim``.
        """
        super().__init__()

        if min(hidden_size, num_attention_heads, head_dim) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_attention_heads ({num_attention_heads}) and "
                f"head_dim ({head_dim}) must be positive."
            )
        if rope_dim is not None and not 0 < rope_dim <= head_dim:
            raise ValueError(f"rope_dim ({rope_dim}) must be in (0, head_dim ({head_dim})].")

        self._head_dim = head_dim
        self._scaling = head_dim**-0.5
        self._rope_dim: int | None = rope_dim
        self._nope_dim: int = head_dim - rope_dim if rope_dim is not None else 0

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        if enable_output_gate:
            self.gate_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        else:
            self.gate_proj = None
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        if qk_norm_eps is not None:
            self.q_norm: RMSNorm | None = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
        else:
            self.q_norm = None

        self.rope = RotaryEmbeddingApplicator(style=rope_style)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)
        self._window = window

    def _apply_rope_q(self, query_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self._rope_dim is not None:
            q_rope, q_nope = query_states.split([self._rope_dim, self._nope_dim], dim=-1)
            q_rope = self.rope.rotate(q_rope, cos, sin)
            return torch.cat([q_rope, q_nope], dim=-1)
        return self.rope.rotate(query_states, cos, sin)

    def _validate_shared_kv(self, query_states: torch.Tensor, shared_kv: KeyValueStates) -> None:
        key = shared_kv.key
        value = shared_kv.value
        if key.ndim != 4 or key.shape != value.shape:
            raise ValueError(
                f"shared_kv.key ({tuple(key.shape)}) and shared_kv.value ({tuple(value.shape)}) must be 4D tensors "
                "with identical shapes (batch, seq_len, num_kv_heads, head_dim)."
            )
        if key.shape[:2] != query_states.shape[:2] or key.shape[-1] != self._head_dim:
            raise ValueError(
                f"shared_kv shape ({tuple(key.shape)}) is incompatible with query shape ({tuple(query_states.shape)})."
            )
        if key.shape[2] == 0 or query_states.shape[2] % key.shape[2] != 0:
            raise ValueError(
                f"Query head count ({query_states.shape[2]}) must be a positive multiple of "
                f"shared_kv head count ({key.shape[2]})."
            )
        if {key.device, value.device} != {query_states.device}:
            raise ValueError(
                f"shared_kv devices ({key.device}, {value.device}) must match query device ({query_states.device})."
            )
        if {key.dtype, value.dtype} != {query_states.dtype}:
            raise ValueError(
                f"shared_kv dtypes ({key.dtype}, {value.dtype}) must match query dtype ({query_states.dtype})."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        shared_kv: KeyValueStates,
    ) -> torch.Tensor:
        """Computes attention using shared keys and values from a producing layer.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE. Shape of each:
                ``(batch, seq_len, rope_dim)`` with partial RoPE, ``(batch, seq_len, head_dim)`` otherwise.
            varlen: The segment boundaries of a concatenated row, or ``None`` if every row is one segment. With it,
                attention is block-diagonal over the segments.
            shared_kv: Rotated keys and projected values returned by a producing ``GroupedQueryAttention``
                layer with ``return_kv=True``.

        Returns:
            The attention output tensor. Shape: ``(batch, seq_len, hidden_size)``.

        Raises:
            ValueError: If ``shared_kv`` does not match the query shape, head grouping, dtype or device.
        """
        input_shape = hidden_states.shape[:-1]
        query_states = self.q_proj(hidden_states).view(*input_shape, -1, self._head_dim)
        if self.q_norm is not None:
            query_states = self.q_norm(query_states)

        self._validate_shared_kv(query_states, shared_kv)

        cos, sin = position_embeddings
        query_states = self._apply_rope_q(query_states, cos.to(query_states.dtype), sin.to(query_states.dtype))

        outputs = self_attention(
            query_states, shared_kv.key, shared_kv.value, varlen, self._window, self._scaling, self.kernel
        ).reshape(*input_shape, -1)

        if self.gate_proj is not None:
            outputs = outputs * torch.sigmoid(self.gate_proj(hidden_states))

        return self.o_proj(outputs)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        if self.gate_proj is not None:
            self.gate_proj.reset_parameters()
        self.o_proj.reset_parameters()
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
