import torch
from d9d_kernels.dsa import IndexedKeys
from torch import nn

from d9d.nn.late_init import ModuleLateInit
from d9d.nn.positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle

from .loss import indexer_kl_loss
from .selection import additive_bias, detached_projections, expand_attention_bias, score_keys, select_keys

__all__ = ["LightningIndexer", "build_sparse_selection_mask", "indexer_kl_loss"]


class LightningIndexer(nn.Module, ModuleLateInit):
    """Per-token top-k selector for DeepSeek Sparse Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        top_k: int,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
    ) -> None:
        """Constructs the LightningIndexer.

        Args:
            hidden_size: Model hidden dimension that queries and keys are derived from.
            num_heads: Number of indexer heads (``H_I``). Kept small for efficiency.
            head_dim: Per-head dimension of the indexer queries and keys (``d_I``).
            top_k: Number of preceding tokens selected per query. When a sequence is
                shorter than ``top_k`` the selection degrades gracefully to dense attention.
            rope_style: Rotary embedding layout style alignment.
            rope_dim: Dimension of the RoPE sub-vector of an indexer head. It must match the
                dimension of the ``(cos, sin)`` embeddings the main attention is driven with.
                If ``None``, RoPE is applied to the full ``head_dim``.

        Raises:
            ValueError: If dimensions or top-k are invalid, or the rotary width is odd or exceeds the head width.
        """
        super().__init__()
        if min(num_heads, head_dim, top_k) < 1:
            raise ValueError(f"num_heads ({num_heads}), head_dim ({head_dim}) and top_k ({top_k}) must be positive.")
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._top_k = top_k
        self._weight_scale = num_heads**-0.5

        self._rope_dim = rope_dim if rope_dim is not None else head_dim
        self._nope_dim = head_dim - self._rope_dim

        if self._rope_dim < 0 or self._rope_dim % 2:
            raise ValueError(f"Indexer rope_dim ({self._rope_dim}) must be non-negative and even.")
        if self._nope_dim < 0:
            raise ValueError(f"Indexer rope_dim ({self._rope_dim}) must not exceed head_dim ({head_dim}).")

        # Per-head indexer queries, a single shared key, and per-head scalar gates.
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, num_heads, bias=False)

        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    @property
    def top_k(self) -> int:
        """Number of preceding tokens each query selects."""
        return self._top_k

    def _apply_rope(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotates the leading ``rope_dim`` components of the indexer queries and keys.

        Returns:
            A tuple of the rotated query and key states.
        """
        if self._rope_dim == 0:
            return query_states, key_states
        cos, sin = position_embeddings
        cos, sin = cos.to(query_states.dtype), sin.to(query_states.dtype)

        if self._nope_dim == 0:
            return self.rope(query_states, key_states, cos, sin)

        q_rope, q_nope = query_states.split([self._rope_dim, self._nope_dim], dim=-1)
        k_rope, k_nope = key_states.split([self._rope_dim, self._nope_dim], dim=-1)
        q_rope, k_rope = self.rope(q_rope, k_rope, cos, sin)
        return torch.cat([q_rope, q_nope], dim=-1), torch.cat([k_rope, k_nope], dim=-1)

    def index_scores(
        self,
        hidden_states: torch.Tensor,
        attention_bias: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Computes the index score between every query and every key token.

        The scores are accumulated in float32 regardless of the input dtype so that
        the subsequent top-k ranking is not perturbed by low-precision rounding.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_bias: Optional boolean mask (True allows a key) or additive bias, e.g. a
                causal bias holding ``-inf`` at disallowed positions. Shape broadcastable
                to ``(batch, seq_len, seq_len)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.
                Each tensor shape: ``(batch, seq_len, rope_dim)``.

        Returns:
            Index scores. Shape: ``(batch, seq_len_q, seq_len_k)``.
        """
        q, k, weights = self.project(hidden_states, position_embeddings)
        scores = score_keys(q, k, weights)
        return scores if attention_bias is None else scores + additive_bias(attention_bias)

    def project(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects the rotated indexer queries, shared keys and scalar head weights.

        Returns:
            Rotated queries, shared keys and head weights in the projection dtype.
        """
        q = self.q_proj(hidden_states).unflatten(-1, (self._num_heads, self._head_dim))
        k = self.k_proj(hidden_states).unsqueeze(2)
        q, k = self._apply_rope(q, k, position_embeddings)
        weights = self.weights_proj(hidden_states) * self._weight_scale
        return q, k.squeeze(2), weights

    def select_top_k(
        self,
        hidden_states: torch.Tensor,
        attention_bias: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Selects the indices of the top-k scoring key tokens for each query.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_bias: Optional boolean mask or additive bias applied before ranking (see ``index_scores``).
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.

        Returns:
            Indices of the selected key tokens. Shape: ``(batch, seq_len_q, k)`` where
            ``k = min(top_k, seq_len_k)``. When fewer than ``k`` scores are finite,
            the remaining indices refer to masked keys. The additive mask returned by
            ``forward()`` keeps those keys excluded.
        """
        with detached_projections(hidden_states.device):
            projections = self.project(hidden_states, position_embeddings)
            batch, seq = hidden_states.shape[:2]
            bias = (
                None
                if attention_bias is None
                else additive_bias(attention_bias).broadcast_to((batch, seq, seq))[:, None]
            )
            return select_keys(*projections, self.top_k, bias, causal=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_bias: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Builds the additive selection mask for the fine-grained token selection.

        The mask holds ``0`` at the top-k selected positions and ``-inf`` everywhere
        else, ready to be added to attention logits before the softmax.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_bias: Optional boolean mask or additive bias applied before ranking (see ``index_scores``).
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.

        Returns:
            Additive selection mask. Shape: ``(batch, seq_len_q, seq_len_k)``.
        """
        if attention_bias is not None:
            attention_bias = additive_bias(attention_bias)
        top_k_indices = self.select_top_k(hidden_states, attention_bias, position_embeddings)
        # Queries and keys are both derived from hidden_states, so the mask is square.
        batch, seq_len, _ = hidden_states.shape
        mask = hidden_states.new_full((batch, seq_len, seq_len), float("-inf"))
        mask.scatter_(-1, top_k_indices, 0.0)
        return mask if attention_bias is None else mask.masked_fill(attention_bias.isneginf(), -torch.inf)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.weights_proj.reset_parameters()


def build_sparse_selection_mask(
    indexer: LightningIndexer,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Builds the additive causal top-k mask for a dense attention backend.

    Returns:
        Additive mask broadcastable to the attention logits.
    """
    heads = attention_mask.size(-3) if attention_mask is not None and attention_mask.ndim >= 3 else 1
    batch, seq, _ = hidden_states.shape
    bias = expand_attention_bias(attention_mask, batch, heads, seq)
    if indexer.top_k >= seq:
        positions = torch.arange(seq, device=hidden_states.device)
        future = positions > positions[:, None]
        if bias is not None:
            return bias.masked_fill(future, -torch.inf)
        return hidden_states.new_zeros((seq, seq)).masked_fill_(future, -torch.inf).expand(batch, 1, seq, seq)
    with detached_projections(hidden_states.device):
        projections = indexer.project(hidden_states, position_embeddings)
        indices = select_keys(*projections, indexer.top_k, bias)
    return IndexedKeys(indices, bias).dense_mask(hidden_states.dtype)
