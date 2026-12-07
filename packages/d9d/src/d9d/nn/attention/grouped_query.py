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
from .types import KeySelection, VarlenMetadata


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
        *,
        reuse_kv: bool = False,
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
            reuse_kv: Omit K/V projections and receive the producer's rotated keys and values.
            sdpa_backend: Configuration for the scaled dot-product attention backend. If ``None``,
                the backend is auto-detected by ``build_sdpa_backend``.

        Raises:
            ValueError: If the head counts are not positive or the query heads cannot be grouped evenly.
        """
        super().__init__()

        if num_key_value_heads <= 0 or num_attention_heads <= 0 or num_attention_heads % num_key_value_heads:
            raise ValueError(
                f"num_attention_heads ({num_attention_heads}) must be a positive multiple of "
                f"num_key_value_heads ({num_key_value_heads})."
            )
        self._head_dim = head_dim
        self._num_key_value_groups = num_attention_heads // num_key_value_heads
        self._scaling = head_dim**-0.5
        self._rope_dim: int | None = rope_dim

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)

        if enable_output_gate:
            self.gate_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        else:
            self.gate_proj = None

        self.k_proj = None if reuse_kv else nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)

        self.v_proj = None if reuse_kv else nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)

        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.q_norm: RMSNorm | None
        self.k_norm: RMSNorm | None

        if qk_norm_eps is not None:
            self.q_norm = RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
            self.k_norm = None if reuse_kv else RMSNorm(head_dim, eps=qk_norm_eps, zero_centered=qk_norm_zero_centered)
        else:
            self.q_norm = None
            self.k_norm = None

        self.rope = RotaryEmbeddingApplicator(style=rope_style)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)
        self._window = window
        self._eager_selection = isinstance(sdpa_backend, EagerSdpaBackendConfig)

    @property
    def scaling(self) -> float:
        """The softmax scaling factor for attention and distillation."""
        return self._scaling

    def project_query_key_value(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        *,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects the inputs into the query, key and value states consumed by the attention kernel.

        The optional QK-Norm and RoPE are already applied to the returned states.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.
            shared_kv: Producer projections for a shared layer.

        Returns:
            A tuple of query, key and value states. Shapes: ``(batch, seq_len, num_heads, head_dim)``
            for the queries and ``(batch, seq_len, num_kv_heads, head_dim)`` for the keys and values.

        Raises:
            ValueError: If ``shared_kv`` is missing in a shared layer, does not match the layer, or is passed to a
                layer that is not shared.
        """
        # Expose projections as an independent FSDP forward method for dense indexer warm-up.
        return self._project_qkv(hidden_states, position_embeddings, shared_kv)

    def _project_qkv(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (*hidden_states.shape[:-1], -1, self._head_dim)
        q = self.q_proj(hidden_states).view(shape)
        if self.q_norm is not None:
            q = self.q_norm(q)
        cos, sin = (t.to(q.dtype) for t in position_embeddings)
        if self.k_proj is None or self.v_proj is None:
            if shared_kv is None:
                raise ValueError(
                    "A shared GQA layer requires shared_kv from a producer. "
                    "Pass the keys and values that the producer returns with return_kv=True."
                )
            k, v = shared_kv
            expected = (*hidden_states.shape[:2], q.size(2) // self._num_key_value_groups, self._head_dim)
            if (
                k.shape != expected
                or v.shape != expected
                or k.device != q.device
                or v.device != q.device
                or k.dtype != q.dtype
                or v.dtype != q.dtype
            ):
                raise ValueError(
                    f"shared_kv shapes ({tuple(k.shape)}, {tuple(v.shape)}), dtypes ({k.dtype}, {v.dtype}) and "
                    f"devices ({k.device}, {v.device}) must match the expected shape ({expected}), dtype ({q.dtype}) "
                    f"and device ({q.device})."
                )
            q = self.rope.rotate(q, cos, sin)
        else:
            if shared_kv is not None:
                raise ValueError("Only a shared GQA layer accepts shared_kv. Construct the layer with reuse_kv=True.")
            k = self.k_proj(hidden_states).view(shape)
            if self.k_norm is not None:
                k = self.k_norm(k)
            v = self.v_proj(hidden_states).view(shape)
            q, k = self.rope(q, k, cos, sin)
        return q, k, v

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | KeySelection | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: Literal[False] = False,
        return_query_key: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | KeySelection | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: Literal[False] = False,
        return_query_key: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | KeySelection | None = None,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_query_key: Literal[False] = False,
        return_kv: Literal[True],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        attention_mask: torch.Tensor | IndexedKeys | KeySelection | None = None,
        return_query_key: bool = False,
        shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    ):
        """Computes the attention operation.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE. Shape of each:
                ``(batch, seq_len, rope_dim)`` with partial RoPE, ``(batch, seq_len, head_dim)`` otherwise.
            varlen: The segment boundaries of a concatenated row, or ``None`` if every row is one segment. With it,
                attention is block-diagonal over the segments.
            attention_mask: A dense mask or additive bias, the selected keys of an ``IndexedKeys``, or a
                ``KeySelection`` that attends by itself, e.g. ``MiniMaxBlocks``.
            return_query_key: Also return the rotated queries and keys for attention distillation.
            shared_kv: Rotated keys and projected values from the matching attention type in the same forward.
            return_kv: Pair the output with keys and values for subsequent layers.

        Returns:
            The projected attention output, optionally paired with K/V or followed by Q and K.
            Output shape: ``(batch, seq_len, hidden_size)``.

        Raises:
            ValueError: If the shared K/V or auxiliary output flags are incompatible with this layer.
        """
        if return_kv and return_query_key:
            raise ValueError(
                f"return_kv ({return_kv}) and return_query_key ({return_query_key}) must not both be True. "
                "Select one auxiliary output."
            )
        input_shape = hidden_states.shape[:-1]

        query_states, key_states, value_states = self._project_qkv(hidden_states, position_embeddings, shared_kv)

        match attention_mask:
            case None:
                outputs = self_attention(
                    query_states, key_states, value_states, varlen, self._window, self._scaling, self.kernel
                )
            case torch.Tensor() | IndexedKeys():
                outputs = selected_self_attention(
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    varlen,
                    self._window,
                    self._scaling,
                    eager=self._eager_selection,
                )
            case _:
                outputs = attention_mask.attend(
                    query_states, key_states, value_states, self._scaling, varlen, self._window
                )
        outputs = outputs.reshape(*input_shape, -1)

        if self.gate_proj is not None:
            outputs = outputs * torch.sigmoid(self.gate_proj(hidden_states))

        outputs = self.o_proj(outputs)
        if return_kv:
            return outputs, (key_states, value_states)
        return (outputs, query_states, key_states) if return_query_key else outputs

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        if self.k_proj is not None and self.v_proj is not None:
            self.k_proj.reset_parameters()
            self.v_proj.reset_parameters()

        if self.gate_proj is not None:
            self.gate_proj.reset_parameters()

        self.o_proj.reset_parameters()

        if self.q_norm is not None:
            self.q_norm.reset_parameters()

        if self.k_norm is not None:
            self.k_norm.reset_parameters()
