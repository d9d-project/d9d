from contextlib import nullcontext
from typing import Literal, overload

import torch
import torch.nn.functional as F
from d9d_kernel.sparse_attention import block_relu_scores, selected_dots
from torch import nn

from ...late_init import ModuleLateInit
from ...normalization import RMSNorm
from ...positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from ..sdpa.backend import AnySdpaBackendConfig, SdpaBackend, build_sdpa_backend
from ..types import VarlenMetadata
from .attend import chunk_size_for, detached_projections, run_chunked_loss, sparse_attend
from .microblocks import MICROBLOCK_SIZE, Microblocks
from .projections import GroupedQueryProjections
from .types import IndexRouting, SparseAttentionOutput


def _select_microblocks(
    q: torch.Tensor,
    k: torch.Tensor,
    layout: Microblocks,
    num_blocks_budget: int,
) -> torch.Tensor:
    batch, seq_len, _, _ = q.shape
    total_blocks = layout.num_blocks
    count = min(num_blocks_budget, total_blocks)
    if batch == 0 or seq_len == 0 or count == 0:
        return torch.full((batch, seq_len, count), -1, device=q.device, dtype=torch.int32)

    out = torch.full((batch, seq_len, count), -1, device=q.device, dtype=torch.int32)
    chunk = chunk_size_for(batch, total_blocks)

    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        scores = block_relu_scores(q, k, layout.lo, layout.hi, start=start, rows=end - start, width=total_blocks)
        values, ids = scores.topk(count, dim=-1, sorted=False)
        out[:, start:end] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
    return out


class QwenBlockIndexer(nn.Module, ModuleLateInit):
    """Four-token microblock indexer used by Qwen Sparse Attention (QSA)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_blocks_budget: int,
        rope_style: RotaryEmbeddingStyle,
        rope_dim: int | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        """Constructs the ``QwenBlockIndexer`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_heads: Number of indexer heads.
            head_dim: Per-head dimension of indexer queries and pooled block keys.
            num_blocks_budget: Maximum number of complete four-token blocks selected per query.
            rope_style: Rotary embedding layout style.
            rope_dim: Number of leading dimensions rotated by RoPE. Defaults to ``head_dim``.
            norm_eps: Epsilon for the index Q and K RMSNorm layers.

        Raises:
            ValueError: If any dimension is non-positive or ``rope_dim`` is odd or out of range.
        """
        super().__init__()
        if min(hidden_size, num_heads, head_dim, num_blocks_budget) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_heads ({num_heads}), head_dim ({head_dim}) and "
                f"num_blocks_budget ({num_blocks_budget}) must be positive."
            )
        actual_rope_dim = head_dim if rope_dim is None else rope_dim
        if actual_rope_dim < 0 or actual_rope_dim % 2 != 0 or actual_rope_dim > head_dim:
            raise ValueError(f"rope_dim ({actual_rope_dim}) must be even and in [0, head_dim ({head_dim})].")

        self._num_heads = num_heads
        self._head_dim = head_dim
        self._num_blocks_budget = num_blocks_budget
        self._rope_dim = actual_rope_dim
        self._nope_dim = head_dim - actual_rope_dim

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=norm_eps)
        self.rope = RotaryEmbeddingApplicator(style=rope_style)

    @property
    def num_blocks_budget(self) -> int:
        """Maximum number of complete four-token blocks selected per query."""
        return self._num_blocks_budget

    def _rotate(self, states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self._rope_dim == 0:
            return states
        cos_t = cos.to(states.dtype)
        sin_t = sin.to(states.dtype)
        if self._nope_dim > 0:
            r, n = states.split([self._rope_dim, self._nope_dim], dim=-1)
            return torch.cat([self.rope.rotate(r, cos_t, sin_t), n], dim=-1)
        return self.rope.rotate(states, cos_t, sin_t)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        layout: Microblocks,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Projects rotated indexer queries and pooled four-token block keys.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            layout: Precomputed ``Microblocks`` layout for the sequence.

        Returns:
            Tuple ``(queries, block_keys)`` with shapes ``(batch, seq_len, num_heads, head_dim)``
            and ``(batch, num_blocks, head_dim)``.
        """
        cos, sin = position_embeddings
        q = self.q_norm(self.q_proj(hidden_states).unflatten(-1, (self._num_heads, self._head_dim)))
        q = self._rotate(q, cos, sin).contiguous()

        k_tok = self.k_proj(hidden_states)
        if layout.num_blocks == 0:
            k_blocks = k_tok.new_empty((hidden_states.shape[0], 0, self._head_dim))
            return q, k_blocks

        members = layout.members()
        pooled = k_tok[:, members].float().mean(dim=2).to(k_tok.dtype)
        pooled = self.k_norm(pooled).unsqueeze(2)
        starts_long = layout.starts.to(torch.int64)
        k_blocks = self._rotate(pooled, cos[:, starts_long], sin[:, starts_long]).squeeze(2).contiguous()
        return q, k_blocks

    def route(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        *,
        need_state: bool,
        select: bool = True,
    ) -> IndexRouting:
        """Selects top-k complete microblocks and expands them with each query's causal tail.

        Args:
            hidden_states: Detached hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Detached ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            need_state: Whether to retain differentiable projections for ``compute_loss``.
            select: Whether to select microblocks and expand token indices.

        Returns:
            ``IndexRouting`` containing expanded token indices and state ``(iq, ik, blocks, layout)``.
        """
        layout = Microblocks.build(hidden_states.shape[1], hidden_states.device, varlen)
        ctx = nullcontext() if need_state else detached_projections(hidden_states.device)
        with ctx:
            iq, ik = self(hidden_states, position_embeddings, layout)

        if not select:
            return IndexRouting(indices=None, state=(iq, ik, None, layout), is_warmup=True)

        blocks = _select_microblocks(iq.detach(), ik.detach(), layout, self._num_blocks_budget)
        token_ids = layout.expand_blocks_with_tail(blocks)
        state = (iq, ik, blocks, layout) if need_state else None
        return IndexRouting(indices=token_ids, state=state, is_warmup=False)

    def _selected_kl(
        self,
        iq: torch.Tensor,
        ik: torch.Tensor,
        blocks: torch.Tensor,
        token_ids: torch.Tensor,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
    ) -> torch.Tensor:
        batch, seq_len, teacher_heads, _ = teacher_q.shape
        num_sel = blocks.shape[-1]
        if batch == 0 or seq_len == 0 or num_sel == 0:
            return iq.flatten()[:0].float().sum() + ik.flatten()[:0].float().sum()

        per_query = max(teacher_heads, self._num_heads) * (num_sel * MICROBLOCK_SIZE + 3)
        chunk = chunk_size_for(batch, per_query)
        ik_4d = ik.unsqueeze(2)

        def _chunk(start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                ids = blocks[:, start:end]
                tok = token_ids[:, start:end]
                with torch.no_grad():
                    t_dots = selected_dots(teacher_q[:, start:end], teacher_k, tok) * attention_scale
                    t_logits = t_dots.masked_fill(tok[:, :, None, :] < 0, -torch.inf)
                    log_head_avg = t_logits.log_softmax(dim=-1).logsumexp(dim=2)
                    blk_log = log_head_avg[..., : num_sel * MICROBLOCK_SIZE].unflatten(-1, (num_sel, MICROBLOCK_SIZE))
                    blk_max = blk_log.amax(dim=-1)
                    empty = (ids < 0).all(dim=-1, keepdim=True)
                    target = blk_max.masked_fill(empty, 0.0).softmax(dim=-1).masked_fill(empty, 0.0)
                s_scores = selected_dots(q_all[:, start:end], k_all, ids).relu().sum(dim=2)
                log_p = s_scores.masked_fill(ids < 0, -torch.inf).masked_fill(empty, 0.0).log_softmax(dim=-1)
                return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum()

        total = run_chunked_loss(seq_len, chunk, _chunk, (iq, ik_4d), iq.device)
        return total / (batch * seq_len)

    def _dense_kl(
        self,
        iq: torch.Tensor,
        ik: torch.Tensor,
        layout: Microblocks,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        batch, seq_len, teacher_heads, _ = teacher_q.shape
        if batch == 0 or seq_len == 0 or layout.num_blocks == 0:
            return iq.flatten()[:0].float().sum() + ik.flatten()[:0].float().sum()

        kv_heads = teacher_k.shape[2]
        groups = teacher_heads // kv_heads
        seg_starts = None if varlen is None else varlen.segment_bounds(seq_len)[0]
        positions = torch.arange(seq_len, device=iq.device)
        blk_cols = torch.arange(layout.num_blocks, device=iq.device)
        block_tokens = layout.members().reshape(-1)
        chunk = chunk_size_for(batch, max(teacher_heads, self._num_heads) * seq_len)

        def _chunk(start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                with torch.no_grad():
                    causal = positions[None, :] > positions[start:end, None]
                    if seg_starts is not None:
                        causal = causal | (positions[None, :] < seg_starts[start:end, None])
                    tq = teacher_q[:, start:end].float().unflatten(2, (kv_heads, groups))
                    logits = torch.einsum("brkgd,bskd->bkgrs", tq, teacher_k.float()).flatten(1, 2) * attention_scale
                    probs = logits.masked_fill(causal[None, None], -torch.inf).softmax(dim=-1).mean(dim=1)
                    blk_probs = (
                        probs[..., block_tokens].unflatten(-1, (layout.num_blocks, MICROBLOCK_SIZE)).amax(dim=-1)
                    )
                    valid = (blk_cols[None, :] >= layout.lo[start:end, None]) & (
                        blk_cols[None, :] < layout.hi[start:end, None]
                    )
                    blk_probs = blk_probs.masked_fill(~valid.unsqueeze(0), 0.0)
                    denom = blk_probs.sum(dim=-1, keepdim=True)
                    target = blk_probs / denom.where(denom > 0.0, 1.0)
                s_dots = torch.einsum("brhd,bkd->brhk", q_all[:, start:end].float(), k_all.float())
                s_scores = F.relu(s_dots).sum(dim=2).masked_fill(~valid.unsqueeze(0), -torch.inf)
                empty = ~valid.any(dim=-1, keepdim=True).unsqueeze(0)
                log_p = s_scores.masked_fill(empty, 0.0).log_softmax(dim=-1).masked_fill(target.eq(0), 0.0)
                return (torch.special.xlogy(target, target) - target * log_p).sum()

        total = run_chunked_loss(seq_len, chunk, _chunk, (iq, ik), iq.device)
        return total / (batch * seq_len)

    def compute_loss(
        self,
        routing: IndexRouting,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Computes the block-level KL distillation loss against detached main-attention Q and K.

        Args:
            routing: Routing payload produced by ``route(..., need_state=True)``.
            teacher_q: Detached main-attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            teacher_k: Detached main-attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            attention_scale: Main attention softmax scale.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.

        Raises:
            ValueError: If ``routing.state`` is ``None``.
        """
        if routing.state is None:
            raise ValueError("routing.state is required to compute the QSA indexer loss.")
        iq, ik, blocks, layout = routing.state
        if routing.is_warmup or blocks is None or routing.indices is None:
            return self._dense_kl(iq, ik, layout, teacher_q, teacher_k, attention_scale, varlen)
        return self._selected_kl(iq, ik, blocks, routing.indices, teacher_q, teacher_k, attention_scale)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.q_norm.reset_parameters()
        self.k_norm.reset_parameters()


class QwenSparseAttention(nn.Module, ModuleLateInit):
    """Qwen Sparse Attention (QSA): gated grouped-query attention over four-token microblocks."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rope_style: RotaryEmbeddingStyle,
        *,
        rope_dim: int | None = None,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        token_budget: int = 2048,
        qk_norm_eps: float | None = None,
        index_norm_eps: float = 1e-6,
        enable_output_gate: bool = True,
        sdpa_backend: AnySdpaBackendConfig | None = None,
    ) -> None:
        """Constructs the ``QwenSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of key/value heads.
            head_dim: Dimensionality of a single attention head.
            rope_style: Rotary embedding layout style.
            rope_dim: Dimension of the RoPE sub-vector shared by attention and indexer. If ``None``,
                defaults to ``min(head_dim, index_head_dim)``.
            index_n_heads: Number of indexer heads.
            index_head_dim: Per-head dimension of the indexer queries and pooled block keys.
            token_budget: Token budget for selected complete four-token blocks (positive multiple of 4).
            qk_norm_eps: Epsilon for optional attention Q and K RMSNorm.
            index_norm_eps: Epsilon for the indexer Q and K RMSNorm.
            enable_output_gate: If ``True``, enables sigmoid output gating.
            sdpa_backend: Configuration for the dense SDPA backend.

        Raises:
            ValueError: If ``token_budget`` is not a positive multiple of 4 or any dimension is invalid.
        """
        super().__init__()
        if token_budget <= 0 or token_budget % MICROBLOCK_SIZE != 0:
            raise ValueError(f"token_budget ({token_budget}) must be a positive multiple of {MICROBLOCK_SIZE}.")
        if min(head_dim, index_n_heads, index_head_dim) < 1:
            raise ValueError(
                f"head_dim ({head_dim}), index_n_heads ({index_n_heads}) and index_head_dim ({index_head_dim}) "
                "must be positive."
            )
        actual_rope_dim = min(head_dim, index_head_dim) if rope_dim is None else rope_dim
        if actual_rope_dim < 0 or actual_rope_dim % 2 != 0 or actual_rope_dim > min(head_dim, index_head_dim):
            raise ValueError(
                f"rope_dim ({actual_rope_dim}) must be even and in [0, min(head_dim, index_head_dim) "
                f"({min(head_dim, index_head_dim)})]."
            )

        self._scaling = head_dim**-0.5
        self.projections = GroupedQueryProjections(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_norm_eps=qk_norm_eps,
            rope_style=rope_style,
            rope_dim=None if actual_rope_dim == head_dim else actual_rope_dim,
        )
        self.indexer = QwenBlockIndexer(
            hidden_size=hidden_size,
            num_heads=index_n_heads,
            head_dim=index_head_dim,
            num_blocks_budget=token_budget // MICROBLOCK_SIZE,
            rope_style=rope_style,
            rope_dim=actual_rope_dim,
            norm_eps=index_norm_eps,
        )
        self.gate_proj: nn.Linear | None = (
            nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False) if enable_output_gate else None
        )
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[False] = False,
    ) -> SparseAttentionOutput: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: Literal[True],
    ) -> torch.Tensor: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> SparseAttentionOutput | torch.Tensor:
        """Computes Qwen Sparse Attention over selected four-token blocks and each query's causal tail.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the block-level indexer KL loss.
            indexer_warmup: If ``True``, returns only the full-history dense warm-up KL loss.

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``, or the scalar
            fp32 warm-up loss when ``indexer_warmup`` is ``True``.
        """
        x_det = hidden_states.detach()
        rope_det = (position_embeddings[0].detach(), position_embeddings[1].detach())
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                q, k, _ = self.projections(hidden_states, position_embeddings)
            routing = self.indexer.route(x_det, rope_det, varlen, need_state=True, select=False)
            return self.indexer.compute_loss(routing, q, k, self._scaling, varlen)

        routing = self.indexer.route(x_det, rope_det, varlen, need_state=return_indexer_loss, select=True)
        q, k, v = self.projections(hidden_states, position_embeddings)
        attn = sparse_attend(q, k, v, routing.indices, None, self._scaling, self.kernel).flatten(2)
        if self.gate_proj is not None:
            attn = attn * torch.sigmoid(self.gate_proj(hidden_states))
        output = self.o_proj(attn)

        loss = (
            self.indexer.compute_loss(routing, q.detach(), k.detach(), self._scaling, varlen)
            if return_indexer_loss
            else None
        )
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes the dense warm-up KL loss over all complete four-token blocks.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.
        """
        return self(hidden_states, position_embeddings, varlen, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.indexer.reset_parameters()
        if self.gate_proj is not None:
            self.gate_proj.reset_parameters()
        self.o_proj.reset_parameters()
