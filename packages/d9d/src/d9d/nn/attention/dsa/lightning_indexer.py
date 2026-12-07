import torch
from torch import nn

from d9d.nn.late_init import ModuleLateInit
from d9d.nn.positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle

__all__ = ["LightningIndexer"]


class LightningIndexer(nn.Module, ModuleLateInit):
    """The lightning indexer of DeepSeek Sparse Attention, which projects the scores that rank keys."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        top_k: int,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        query_width: int | None = None,
    ) -> None:
        """Constructs the ``LightningIndexer`` object.

        Args:
            hidden_size: Model hidden dimension that queries and keys are derived from.
            num_heads: Number of indexer heads (``H_I``).
            head_dim: Per-head dimension of the indexer queries and keys (``d_I``).
            top_k: Number of preceding tokens selected per query. When a sequence is
                shorter than ``top_k``, each query attends to all preceding tokens.
            rope_style: Rotary embedding layout style alignment.
            rope_dim: Dimension of the RoPE sub-vector of an indexer head. It must match the
                dimension of the ``(cos, sin)`` embeddings the main attention is driven with.
                If ``None``, RoPE is applied to the full ``head_dim``.
            query_width: Width of the input that the queries are projected from, e.g. the query bottleneck of
                MLA as in DeepSeek-V3.2. If ``None``, it is ``hidden_size``.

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
        nope_dim = head_dim - self._rope_dim

        if self._rope_dim < 0 or self._rope_dim % 2:
            raise ValueError(f"Indexer rope_dim ({self._rope_dim}) must be non-negative and even.")
        if nope_dim < 0:
            raise ValueError(f"Indexer rope_dim ({self._rope_dim}) must not exceed head_dim ({head_dim}).")

        # Per-head indexer queries, a single normalized shared key, and per-head scalar gates.
        self.q_proj = nn.Linear(query_width or hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(hidden_size, num_heads, bias=False)

        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    @property
    def top_k(self) -> int:
        """The number of preceding tokens each query selects."""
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
        cos, sin = (t.to(query_states.dtype) for t in position_embeddings)
        return self.rope(query_states, key_states, cos, sin)

    def forward(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects the rotated indexer queries, shared keys and scalar head weights.

        The sparse layers rank keys and compute the indexer loss from these projections. Calling the module rather
        than a method lets FSDP gather its parameters without registering another forward method.

        Args:
            hidden_states: Input tensor, which the keys and head weights are projected from.
                Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Input of the query projection. Shape: ``(batch, seq_len, query_width)``.
            position_embeddings: Tuple of ``(cos, sin)`` tensors for RoPE application.
                Each tensor shape: ``(batch, seq_len, rope_dim)``.

        Returns:
            Rotated queries, shared keys and head weights in the projection dtype. Shapes:
            ``(batch, seq_len, num_heads, head_dim)``, ``(batch, seq_len, head_dim)`` and
            ``(batch, seq_len, num_heads)``.
        """
        q = self.q_proj(query_inputs).unflatten(-1, (self._num_heads, self._head_dim))
        # Autocast runs LayerNorm in fp32. The scorer takes queries and keys of one dtype.
        k = self.k_norm(self.k_proj(hidden_states)).to(q.dtype).unsqueeze(2)
        q, k = self._apply_rope(q, k, position_embeddings)
        weights = self.weights_proj(hidden_states) * self._weight_scale
        return q, k.squeeze(2), weights

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.k_norm.reset_parameters()
        self.weights_proj.reset_parameters()
