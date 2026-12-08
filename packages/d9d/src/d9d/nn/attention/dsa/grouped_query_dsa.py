from d9d.nn.attention.dsa.lightning_indexer import LightningIndexer
from d9d.nn.attention.dsa.sparse_attention import DeepSeekSparseAttention
from d9d.nn.attention.grouped_query import GroupedQueryAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import AnySdpaBackendConfig, EagerSdpaBackendConfig, TorchSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle


class GroupedQuerySparseAttention(DeepSeekSparseAttention):
    """Grouped-query attention over the causal keys chosen by a lightning indexer."""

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
            num_attention_heads: Number of Query heads.
            num_key_value_heads: Number of Key/Value heads. If less than ``num_attention_heads``, GQA/MQA is enabled.
            head_dim: Dimensionality of a single attention head.
            index_n_heads: Number of lightning-indexer heads (``H_I``).
            index_head_dim: Per-head dimension of the lightning indexer (``d_I``).
            index_top_k: Number of tokens each query attends to after selection (``k``).
            qk_norm_eps: Epsilon for the RMSNorm applied to Q and K. If ``None``, normalization is disabled.
            rope_style: Rotary embedding layout style alignment.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to the full ``head_dim``.
            enable_output_gate: If ``True``, enables sigmoid output gating (Qwen 3.5 style).
            qk_norm_zero_centered: If ``True``, uses zero-centered scaling weights for the optional Q and K
                RMSNorm layers (DeepSeek V3 style).
            sdpa_backend: Configuration for the Scaled Dot-Product Attention backend. The backend must
                accept an explicit attention mask; if ``None``, the indexed CUDA kernel is used for supported inputs.

        Raises:
            ValueError: If the selected backend cannot accept an attention mask.
        """
        super().__init__()

        self._num_heads = num_attention_heads
        self._use_kernel = sdpa_backend is None and head_dim <= 256
        match sdpa_backend:
            case None | TorchSdpaBackendConfig() | EagerSdpaBackendConfig():
                pass
            case _:
                raise ValueError(
                    f"DSA requires a mask-capable SDPA backend, but got sdpa_backend ({sdpa_backend.kind}). "
                    "Pass TorchSdpaBackendConfig(), EagerSdpaBackendConfig() or None."
                )
        self.attention = GroupedQueryAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_norm_eps=qk_norm_eps,
            window=AttentionWindow(None, 0),
            rope_style=rope_style,
            rope_dim=rope_dim,
            enable_output_gate=enable_output_gate,
            qk_norm_zero_centered=qk_norm_zero_centered,
            sdpa_backend=sdpa_backend,
        )
        # The indexer reuses the (cos, sin) embeddings of the main attention, so its RoPE
        # sub-vector spans exactly as many dimensions as the main attention rotates.
        self.indexer = LightningIndexer(
            hidden_size=hidden_size,
            num_heads=index_n_heads,
            head_dim=index_head_dim,
            top_k=index_top_k,
            rope_style=rope_style,
            rope_dim=rope_dim if rope_dim is not None else head_dim,
        )
