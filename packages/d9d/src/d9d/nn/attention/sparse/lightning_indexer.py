from contextlib import nullcontext

import torch
import torch.nn.functional as F
from d9d_kernel.sparse_attention import lightning_index_scores, selected_dots
from torch import nn

from ...late_init import ModuleLateInit
from ...positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from ..types import VarlenMetadata
from .attend import (
    chunk_size_for,
    detached_projections,
    kl_divergence_sum,
    run_chunked_loss,
)
from .types import IndexRouting


def _select_causal_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    top_k: int,
    varlen: VarlenMetadata | None,
) -> torch.Tensor:
    batch, seq, _, dim = q.shape
    scale = dim**-0.5
    out = torch.full((batch, seq, top_k), -1, device=q.device, dtype=torch.int32)
    if batch == 0 or seq == 0:
        return out

    seg_starts = None if varlen is None else varlen.segment_bounds(seq)[0]
    chunk = chunk_size_for(batch, seq)

    for start in range(0, seq, chunk):
        end = min(seq, start + chunk)
        scores = lightning_index_scores(q, k, weights, start=start, rows=end - start, width=end, scale=scale)

        if seg_starts is not None:
            key_positions = torch.arange(end, device=q.device)
            scores = scores.masked_fill(key_positions[None, :] < seg_starts[start:end, None], -torch.inf)

        count = min(top_k, end)
        values, ids = scores.topk(count, dim=-1, sorted=False)
        out[:, start:end, :count] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
    return out


class LightningIndexer(nn.Module, ModuleLateInit):
    """DeepSeek-V3.2 lightning indexer that scores and selects causal tokens per query."""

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
            hidden_size: Model hidden dimension used to project keys and per-head weights.
            num_heads: Number of indexer heads.
            head_dim: Per-head dimension of indexer queries and keys.
            top_k: Number of preceding tokens each query selects.
            rope_style: Rotary embedding layout style.
            rope_dim: Number of leading head dimensions rotated by RoPE. Defaults to ``head_dim``.
            query_width: Input width for the query projection (such as the MLA query bottleneck).
                Defaults to ``hidden_size``.

        Raises:
            ValueError: If any dimension is invalid, or ``rope_dim`` is negative, odd, or exceeds ``head_dim``.
        """
        super().__init__()
        actual_query_width = hidden_size if query_width is None else query_width
        if min(hidden_size, actual_query_width, num_heads, head_dim, top_k) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), query_width ({actual_query_width}), num_heads ({num_heads}), "
                f"head_dim ({head_dim}) and top_k ({top_k}) must be positive."
            )
        actual_rope_dim = head_dim if rope_dim is None else rope_dim
        if actual_rope_dim < 0 or actual_rope_dim % 2 != 0 or actual_rope_dim > head_dim:
            raise ValueError(f"rope_dim ({actual_rope_dim}) must be even and in [0, head_dim ({head_dim})].")

        self._num_heads = num_heads
        self._head_dim = head_dim
        self._top_k = top_k
        self._rope_dim = actual_rope_dim
        self._nope_dim = head_dim - actual_rope_dim
        self._weight_scale = num_heads**-0.5

        self.q_proj = nn.Linear(actual_query_width, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    @property
    def top_k(self) -> int:
        """Number of preceding tokens each query selects."""
        return self._top_k

    def _apply_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_dim == 0:
            return q, k
        cos = position_embeddings[0].to(q.dtype)
        sin = position_embeddings[1].to(q.dtype)
        if self._nope_dim > 0:
            q_r, q_n = q.split([self._rope_dim, self._nope_dim], dim=-1)
            k_r, k_n = k.split([self._rope_dim, self._nope_dim], dim=-1)
            q_r, k_r = self.rope(q_r, k_r, cos, sin)
            return torch.cat([q_r, q_n], dim=-1), torch.cat([k_r, k_n], dim=-1)
        return self.rope(q, k, cos, sin)

    def forward(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects rotated indexer queries, normalized shared keys and per-head weights.

        Args:
            hidden_states: Input tensor for key and weight projections. Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Input tensor for the query projection. Shape: ``(batch, seq_len, query_width)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.

        Returns:
            Tuple ``(queries, keys, weights)`` with shapes ``(batch, seq_len, num_heads, head_dim)``,
            ``(batch, seq_len, head_dim)`` and ``(batch, seq_len, num_heads)``.
        """
        q = self.q_proj(query_inputs).unflatten(-1, (self._num_heads, self._head_dim))
        k = self.k_norm(self.k_proj(hidden_states)).to(q.dtype).unsqueeze(2)
        q, k = self._apply_rope(q, k, position_embeddings)
        weights = self.weights_proj(hidden_states) * self._weight_scale
        return q, k.squeeze(2), weights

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
        """Selects top-k causal token indices and optionally retains differentiable projections.

        Args:
            hidden_states: Detached hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Detached query inputs. Shape: ``(batch, seq_len, query_width)``.
            position_embeddings: Detached ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            need_state: If ``True``, retains differentiable projections for ``compute_loss``.
            select: If ``False``, skips top-k selection (dense warm-up mode).

        Returns:
            ``IndexRouting`` with selected token indices (or ``None`` when dense) and optional projected state.
        """
        seq = hidden_states.shape[1]
        history = seq if varlen is None else varlen.max_seqlen
        will_select = select and self._top_k < history
        if not will_select and not need_state:
            return IndexRouting(indices=None, state=None, is_warmup=not select)

        ctx = nullcontext() if need_state else detached_projections(hidden_states.device)
        with ctx:
            iq, ik, iw = self(hidden_states, query_inputs, position_embeddings)

        indices = (
            _select_causal_topk(iq.detach(), ik.detach(), iw.detach(), self._top_k, varlen) if will_select else None
        )
        state = (iq, ik, iw) if need_state else None
        return IndexRouting(indices=indices, state=state, is_warmup=not select)

    def compute_loss(
        self,
        routing: IndexRouting,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Computes the KL distillation loss between the indexer and detached main-attention distributions.

        Args:
            routing: Routing payload produced by ``route(..., need_state=True)``.
            teacher_q: Detached main-attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            teacher_k: Detached main-attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            attention_scale: Softmax scale of the main attention.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.

        Raises:
            ValueError: If ``routing.state`` is ``None``.
        """
        if routing.state is None:
            raise ValueError("routing.state is required to compute the indexer loss.")
        iq, ik, iw = routing.state
        indices = routing.indices
        batch, seq, teacher_heads, _ = teacher_q.shape
        if batch == 0 or seq == 0:
            return torch.zeros((), device=iq.device, dtype=torch.float32)

        index_scale = self._head_dim**-0.5
        if indices is None:
            kv_heads = teacher_k.shape[2]
            groups = teacher_heads // kv_heads
            seg_starts = None if varlen is None else varlen.segment_bounds(seq)[0]
            positions = torch.arange(seq, device=iq.device)
            chunk = chunk_size_for(batch, max(teacher_heads, self._num_heads) * seq)

            def _dense_chunk(
                start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor, w_all: torch.Tensor
            ) -> torch.Tensor:
                with torch.autocast(device_type=q_all.device.type, enabled=False):
                    queries = q_all[:, start:end].float()
                    weights = w_all[:, start:end].float()
                    mask = positions[None, :] > positions[start:end, None]
                    if seg_starts is not None:
                        mask = mask | (positions[None, :] < seg_starts[start:end, None])
                    dots = torch.einsum("brhd,bkd->brhk", queries, k_all.float()) * index_scale
                    scores = (weights.unsqueeze(-1) * F.relu(dots)).sum(dim=2).masked_fill(mask, -torch.inf)
                    with torch.no_grad():
                        teacher_queries = teacher_q[:, start:end].float().unflatten(2, (kv_heads, groups))
                        logits = torch.einsum("brkgd,bskd->bkgrs", teacher_queries, teacher_k.float()).flatten(1, 2)
                        logits = (logits * attention_scale).masked_fill(mask[None, None], -torch.inf)
                    return kl_divergence_sum(scores, logits)

            total = run_chunked_loss(seq, chunk, _dense_chunk, (iq, ik, iw), iq.device)
            return total / (batch * seq)

        chunk = chunk_size_for(batch, max(teacher_heads, self._num_heads) * indices.shape[-1])

        def _sparse_chunk(
            start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor, w_all: torch.Tensor
        ) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                ids = indices[:, start:end]
                invalid = (ids < 0) | (ids >= seq)
                student_dots = selected_dots(q_all[:, start:end], k_all, ids)
                scores = ((student_dots * index_scale).relu() * w_all[:, start:end].float().unsqueeze(-1)).sum(dim=2)
                scores = scores.masked_fill(invalid, -torch.inf)
                with torch.no_grad():
                    teacher_dots = selected_dots(teacher_q[:, start:end], teacher_k, ids)
                    logits = (teacher_dots.transpose(1, 2) * attention_scale).masked_fill(invalid[:, None], -torch.inf)
                return kl_divergence_sum(scores, logits)

        total = run_chunked_loss(seq, chunk, _sparse_chunk, (iq, ik.unsqueeze(2), iw), iq.device)
        return total / (batch * seq)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.k_norm.reset_parameters()
        self.weights_proj.reset_parameters()
