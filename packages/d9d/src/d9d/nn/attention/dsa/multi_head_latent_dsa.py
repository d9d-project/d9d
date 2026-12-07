from d9d.nn.attention.dsa.kpool import KPoolIndexer
from d9d.nn.attention.dsa.lightning_indexer import LightningIndexer
from d9d.nn.attention.dsa.sparse_attention import DeepSeekSparseAttention
from d9d.nn.attention.multi_head_latent import MultiHeadLatentAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import AnySdpaBackendConfig, EagerSdpaBackendConfig, TorchSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle


class MultiHeadLatentSparseAttention(DeepSeekSparseAttention):
    """Multi-head latent attention over the causal keys chosen by a lightning indexer."""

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
        reuse_indices: bool = False,
        index_kpool: int = 1,
        absorb_kv_projection: bool = False,
    ) -> None:
        """Constructs the ``MultiHeadLatentSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of attention heads.
            qk_nope_head_dim: Per-head dimension for the content (no-RoPE) part of Q and K.
            qk_rope_head_dim: Per-head dimension for the RoPE-rotated part of Q and K.
            v_head_dim: Per-head dimension for values.
            kv_lora_rank: Rank of the KV latent compression.
            q_lora_rank: Rank of the Q low-rank path. If ``None``, Q is projected directly.
            qk_down_norm_eps: Epsilon for the RMSNorm applied to the KV and Q latent representations.
            index_n_heads: Number of lightning-indexer heads (``H_I``).
            index_head_dim: Per-head dimension of the lightning indexer (``d_I``).
            index_top_k: Number of tokens each query attends to after selection (``k``).
            rope_style: Rotary embedding layout style alignment.
            index_kpool: Index individual tokens (1) or pool four normalized keys (4).
            reuse_indices: Receive the producer layer's selection and omit this layer's indexer.
            absorb_kv_projection: Attend to the shared KV latent with the key projection folded into each query
                (see ``MultiHeadLatentAttention``). It pays off on H100 for 16 heads, a KV rank of 512, a RoPE
                width of 64, 2048 selected keys and rows of 16384 tokens or more.
            sdpa_backend: Configuration for the Scaled Dot-Product Attention backend. The backend must
                accept an explicit attention mask; if ``None``, the indexed CUDA kernel is used for supported inputs.

        Raises:
            ValueError: If the selected backend cannot accept an attention mask, or ``index_kpool`` is not 1 or 4.
        """
        super().__init__()

        self._num_heads = num_attention_heads
        self._use_kernel = sdpa_backend is None and qk_nope_head_dim + qk_rope_head_dim <= 256
        match sdpa_backend:
            case None | TorchSdpaBackendConfig() | EagerSdpaBackendConfig():
                pass
            case _:
                raise ValueError(
                    f"DSA requires a mask-capable SDPA backend, but got sdpa_backend ({sdpa_backend.kind}). "
                    "Pass TorchSdpaBackendConfig(), EagerSdpaBackendConfig() or None."
                )
        self.attention = MultiHeadLatentAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            kv_lora_rank=kv_lora_rank,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=qk_down_norm_eps,
            window=AttentionWindow(None, 0),
            rope_style=rope_style,
            sdpa_backend=sdpa_backend,
            absorb_kv_projection=absorb_kv_projection,
        )
        # The indexer reuses the (cos, sin) embeddings of the main attention, so its RoPE
        # sub-vector spans the decoupled RoPE dimension of MLA, as in DeepSeek-V3.2.
        if index_kpool not in {1, 4}:
            raise ValueError(f"index_kpool ({index_kpool}) must be 1 or 4.")
        if reuse_indices:
            self.indexer = None
        elif index_kpool == 4:
            self.indexer = KPoolIndexer(
                hidden_size, q_lora_rank or hidden_size, index_n_heads, index_head_dim, index_top_k
            )
        else:
            self.indexer = LightningIndexer(
                hidden_size=hidden_size,
                num_heads=index_n_heads,
                head_dim=index_head_dim,
                top_k=index_top_k,
                rope_style=rope_style,
                rope_dim=qk_rope_head_dim,
                query_width=q_lora_rank,
            )
