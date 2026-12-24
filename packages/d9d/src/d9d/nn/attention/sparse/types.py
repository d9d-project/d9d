from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import torch

from ..types import VarlenMetadata


class IndexRouting(NamedTuple):
    """Routing decision produced by a sparse indexer for one forward pass.

    Implemented as a ``NamedTuple`` so both ``d9d_pytree`` and ``torch.utils.checkpoint``
    traverse all contained tensors automatically.

    Attributes:
        indices: Selected key positions per query (``int32``), or ``None`` when every query
            attends densely over its causal segment.
        state: Indexer-specific projected state retained when computing the auxiliary distillation loss.
        is_warmup: Whether the routing corresponds to a dense warm-up pass.
        shape: ``(batch, seq_len)`` of the producing pass for consumer validation, or ``None``.
        cu_seqlens: Packed segment boundaries of the producer, or None for unpacked inputs.
        loss_fn: Bound indexer loss function used by shared consumers.
    """

    indices: torch.Tensor | None
    state: Any = None
    is_warmup: bool = False
    shape: tuple[int, int] | None = None
    cu_seqlens: torch.Tensor | None = None
    loss_fn: (
        Callable[["IndexRouting", torch.Tensor, torch.Tensor, float, VarlenMetadata | None], torch.Tensor] | None
    ) = None

    def compute_loss(
        self,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Distills a consumer's detached teacher queries and keys into the producer's indexer.

        Args:
            teacher_q: Detached main-attention queries.
            teacher_k: Detached main-attention keys.
            attention_scale: Softmax scale of the consumer's main attention.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.

        Raises:
            ValueError: If this routing does not carry differentiable indexer state.
        """
        if self.state is None or self.loss_fn is None:
            raise ValueError(
                "routing does not carry differentiable indexer state. "
                "Request return_indexer_loss=True (or warm-up) on the producing layer."
            )
        return self.loss_fn(self, teacher_q, teacher_k, attention_scale, varlen)


class SparseAttentionOutput(NamedTuple):
    """Output returned by sparse attention layers.

    Attributes:
        output: Projected attention output. Shape: ``(batch, seq_len, hidden_size)``.
        indexer_loss: Scalar fp32 KL distillation loss when requested, otherwise ``None``.
        routing: Optional ``IndexRouting`` payload for cross-layer index sharing.
    """

    output: torch.Tensor
    indexer_loss: torch.Tensor | None = None
    routing: IndexRouting | None = None


class SparseIndexer(Protocol):
    """Protocol implemented by sparse attention indexers."""

    @property
    def top_k(self) -> int:
        """Number of preceding tokens each query selects."""
        ...

    def route(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        need_state: bool,
        select: bool = True,
    ) -> IndexRouting:
        """Selects causal key indices and optionally retains differentiable projections for loss computation.

        Args:
            hidden_states: Detached model hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Detached query inputs (either hidden states or MLA query bottleneck).
            position_embeddings: Detached ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            need_state: Whether to retain differentiable indexer state for ``compute_loss``.
            select: Whether to run top-k key selection. Set ``False`` during dense warm-up.

        Returns:
            An ``IndexRouting`` containing selected indices and optional indexer state.
        """
        ...

    def compute_loss(
        self,
        routing: IndexRouting,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Computes the scalar KL distillation loss against detached main-attention queries and keys.

        Args:
            routing: Routing payload produced by ``route`` (with ``need_state=True``).
            teacher_q: Detached main-attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            teacher_k: Detached main-attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            attention_scale: Softmax scale of the main attention.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.
        """
        ...

    def reset_parameters(self) -> None:
        """Resets indexer parameters."""
        ...
