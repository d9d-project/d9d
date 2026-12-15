import math
from contextlib import nullcontext
from itertools import pairwise

import torch
import torch.nn.functional as F
from d9d_kernel.sparse_attention import block_max_scores, selected_dots
from torch import nn

from ...late_init import ModuleLateInit
from ...positional import RotaryEmbeddingStyle
from ..sdpa.backend import AnySdpaBackendConfig, SdpaBackend, build_sdpa_backend
from ..types import VarlenMetadata
from .attend import chunk_size_for, detached_projections, run_chunked_loss, sparse_attend
from .projections import GroupedQueryProjections
from .types import IndexRouting, SparseAttentionOutput


def _select_doc_blocks(
    iq_doc: torch.Tensor,
    ik_doc: torch.Tensor,
    block_size: int,
    num_blocks: int,
) -> torch.Tensor:
    batch, doc_len, kv_heads, _ = iq_doc.shape
    total_blocks = math.ceil(doc_len / block_size) if doc_len > 0 else 0
    count = min(num_blocks, total_blocks)
    if batch == 0 or doc_len == 0 or count == 0:
        return torch.empty((batch, doc_len, kv_heads, 0), device=iq_doc.device, dtype=torch.int32)

    local_block = (
        (torch.arange(doc_len, device=iq_doc.device, dtype=torch.int32) // block_size)
        .view(1, doc_len, 1, 1)
        .expand(batch, -1, kv_heads, 1)
    )
    if count == 1:
        return local_block.contiguous()

    out = torch.empty((batch, doc_len, kv_heads, count), device=iq_doc.device, dtype=torch.int32)
    chunk = chunk_size_for(batch, kv_heads * total_blocks)

    for start in range(0, doc_len, chunk):
        end = min(doc_len, start + chunk)
        width = max(count - 1, (end - 1) // block_size + 1)
        scores = block_max_scores(iq_doc, ik_doc, block_size, start=start, rows=end - start, width=width)
        values, ids = scores.topk(count - 1, dim=-1, sorted=False)
        out[:, start:end, :, :-1] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
        out[:, start:end, :, -1:] = local_block[:, start:end]
    return out


def _expand_doc_block_tokens(block_ids: torch.Tensor, block_size: int, doc_offset: int) -> torch.Tensor:
    batch, doc_len, kv_heads, sel_blocks = block_ids.shape
    if sel_blocks == 0:
        return torch.empty((batch, doc_len, kv_heads, 0), device=block_ids.device, dtype=torch.int32)
    offsets = torch.arange(block_size, device=block_ids.device, dtype=torch.int32)
    abs_tokens = (block_ids.unsqueeze(-1) * block_size + doc_offset + offsets).masked_fill(
        block_ids.unsqueeze(-1) < 0, -1
    )
    abs_pos = torch.arange(doc_offset, doc_offset + doc_len, device=block_ids.device, dtype=torch.int32)
    flat = abs_tokens.reshape(batch, doc_len, kv_heads, sel_blocks * block_size)
    return flat.masked_fill(flat > abs_pos[None, :, None, None], -1)


class MiniMaxBlockIndexer(nn.Module, ModuleLateInit):
    """Per-KV-group block indexer used by MiniMax Sparse Attention."""

    def __init__(
        self,
        hidden_size: int,
        num_key_value_heads: int,
        head_dim: int,
        block_size: int,
        num_blocks: int,
    ) -> None:
        """Constructs the ``MiniMaxBlockIndexer`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_key_value_heads: Number of KV groups (one indexer query head per KV group).
            head_dim: Per-head dimension of the indexer queries and keys.
            block_size: Number of tokens in one block.
            num_blocks: Maximum number of blocks selected per query (including the current causal block).

        Raises:
            ValueError: If any argument is not positive.
        """
        super().__init__()
        if min(hidden_size, num_key_value_heads, head_dim, block_size, num_blocks) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_key_value_heads ({num_key_value_heads}), "
                f"head_dim ({head_dim}), block_size ({block_size}) and num_blocks ({num_blocks}) must be positive."
            )
        self._kv_heads = num_key_value_heads
        self._head_dim = head_dim
        self._block_size = block_size
        self._num_blocks = num_blocks
        self.q_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)

    @property
    def block_size(self) -> int:
        """Number of tokens in one block."""
        return self._block_size

    @property
    def num_blocks(self) -> int:
        """Number of blocks selected per query, including its current block."""
        return self._num_blocks

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Projects per-KV-group index queries and shared per-token index keys.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.

        Returns:
            Tuple ``(iq, ik)`` with shapes ``(batch, seq_len, num_kv_heads, head_dim)`` and
            ``(batch, seq_len, head_dim)``.
        """
        iq = self.q_proj(hidden_states).unflatten(-1, (self._kv_heads, self._head_dim))
        ik = self.k_proj(hidden_states)
        return iq, ik

    def _route_documents(
        self,
        iq: torch.Tensor,
        ik: torch.Tensor,
        varlen: VarlenMetadata | None,
        longest: int,
    ) -> torch.Tensor:
        seq_len = iq.shape[1]
        cuts = [0, seq_len] if varlen is None else varlen.cu_seqlens.tolist()
        width_tokens = min(self._num_blocks, math.ceil(longest / self._block_size)) * self._block_size
        parts: list[torch.Tensor] = []
        for doc_start, doc_end in pairwise(cuts):
            doc_blocks = _select_doc_blocks(
                iq[:, doc_start:doc_end], ik[:, doc_start:doc_end], self._block_size, self._num_blocks
            )
            doc_tokens = _expand_doc_block_tokens(doc_blocks, self._block_size, doc_start)
            pad_len = width_tokens - doc_tokens.shape[-1]
            if pad_len > 0:
                doc_tokens = F.pad(doc_tokens, (0, pad_len), value=-1)
            parts.append(doc_tokens)
        if not parts:
            return torch.empty((iq.shape[0], 0, self._kv_heads, 0), device=iq.device, dtype=torch.int32)
        return torch.cat(parts, dim=1)

    def route(
        self,
        hidden_states: torch.Tensor,
        varlen: VarlenMetadata | None,
        *,
        need_state: bool,
        select: bool = True,
    ) -> IndexRouting:
        """Selects per-KV-group block token indices while maintaining FSDP collective symmetry.

        Args:
            hidden_states: Detached hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            need_state: Whether to retain differentiable indexer projections for ``compute_loss``.
            select: Whether to perform sparse block selection (``False`` for dense warm-up).

        Returns:
            ``IndexRouting`` with 4D per-KV-head token indices (or ``None`` when dense) and optional state.
        """
        seq_len = hidden_states.shape[1]
        longest = seq_len if varlen is None else varlen.max_seqlen
        sparse = select and longest > self._block_size * self._num_blocks

        # Run a zero-length projection when neither routing nor loss is needed so FSDP collectives stay matched.
        proj_input = hidden_states if (sparse or need_state) else hidden_states[:, :0]
        ctx = nullcontext() if need_state else detached_projections(hidden_states.device)
        with ctx:
            iq, ik = self(proj_input)

        state = (iq, ik) if need_state else None
        if not sparse:
            return IndexRouting(indices=None, state=state, is_warmup=not select)

        token_ids = self._route_documents(iq.detach(), ik.detach(), varlen, longest)
        return IndexRouting(indices=token_ids, state=state, is_warmup=False)

    def _sparse_kl(
        self,
        iq: torch.Tensor,
        ik: torch.Tensor,
        token_ids: torch.Tensor,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
    ) -> torch.Tensor:
        batch, seq_len, heads, _ = teacher_q.shape
        kv_heads = teacher_k.shape[2]
        group = heads // kv_heads
        count = token_ids.shape[-1]
        if batch == 0 or seq_len == 0 or count == 0:
            return iq.flatten()[:0].float().sum() + ik.flatten()[:0].float().sum()

        index_scale = self._head_dim**-0.5
        ik_exp = ik.unsqueeze(2).expand(-1, -1, kv_heads, -1)
        chunk = chunk_size_for(batch, heads * count)

        def _chunk(start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                ids = token_ids[:, start:end]
                invalid = (ids < 0) | (ids >= seq_len)
                with torch.no_grad():
                    t_dots = selected_dots(teacher_q[:, start:end], teacher_k, ids) * attention_scale
                    t_logits = t_dots.unflatten(2, (kv_heads, group)).masked_fill(invalid.unsqueeze(3), -torch.inf)
                    target = t_logits.softmax(dim=-1).mean(dim=3)
                s_dots = selected_dots(q_all[:, start:end], k_all, ids) * index_scale
                log_p = s_dots.masked_fill(invalid, -torch.inf).log_softmax(dim=-1)
                return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum()

        total = run_chunked_loss(seq_len, chunk, _chunk, (iq, ik_exp), iq.device)
        return total / (batch * seq_len * kv_heads)

    def _dense_kl(
        self,
        iq: torch.Tensor,
        ik: torch.Tensor,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        batch, seq_len, heads, _ = teacher_q.shape
        kv_heads = teacher_k.shape[2]
        group = heads // kv_heads
        if batch == 0 or seq_len == 0:
            return iq.flatten()[:0].float().sum() + ik.flatten()[:0].float().sum()

        index_scale = self._head_dim**-0.5
        seg_starts = None if varlen is None else varlen.segment_bounds(seq_len)[0]
        positions = torch.arange(seq_len, device=iq.device)
        chunk = chunk_size_for(batch, heads * seq_len)

        def _chunk(start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                mask = positions[None, :] > positions[start:end, None]
                if seg_starts is not None:
                    mask = mask | (positions[None, :] < seg_starts[start:end, None])
                with torch.no_grad():
                    tq = teacher_q[:, start:end].float().unflatten(2, (kv_heads, group))
                    t_logits = torch.einsum("brkgd,bskd->brkgs", tq, teacher_k.float()) * attention_scale
                    target = t_logits.masked_fill(mask[None, :, None, None, :], -torch.inf).softmax(dim=-1).mean(dim=3)
                s_logits = torch.einsum("brkd,bsd->brks", q_all[:, start:end].float(), k_all.float()) * index_scale
                log_p = s_logits.masked_fill(mask[None, :, None, :], -torch.inf).log_softmax(dim=-1)
                return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum()

        total = run_chunked_loss(seq_len, chunk, _chunk, (iq, ik), iq.device)
        return total / (batch * seq_len * kv_heads)

    def compute_loss(
        self,
        routing: IndexRouting,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Computes per-KV-group token-level KL divergence against detached main-attention Q and K.

        Args:
            routing: Routing payload produced by ``route(..., need_state=True)``.
            teacher_q: Detached main-attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            teacher_k: Detached main-attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            attention_scale: Softmax scale of the main attention.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch, query positions and KV groups.

        Raises:
            ValueError: If ``routing.state`` is ``None``.
        """
        if routing.state is None:
            raise ValueError("routing.state is required to compute the MiniMax indexer loss.")
        iq, ik = routing.state
        if routing.indices is None:
            return self._dense_kl(iq, ik, teacher_q, teacher_k, attention_scale, varlen)
        return self._sparse_kl(iq, ik, routing.indices, teacher_q, teacher_k, attention_scale)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()


class MiniMaxSparseAttention(nn.Module, ModuleLateInit):
    """MiniMax Sparse Attention: grouped-query attention with per-KV-group block routing."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rope_style: RotaryEmbeddingStyle,
        *,
        index_head_dim: int = 128,
        block_size: int = 128,
        num_blocks: int = 16,
        rope_dim: int | None = None,
        qk_norm_eps: float | None = None,
        sdpa_backend: AnySdpaBackendConfig | None = None,
    ) -> None:
        """Constructs the ``MiniMaxSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_attention_heads: Number of query heads.
            num_key_value_heads: Number of KV groups (each routed independently).
            head_dim: Dimensionality of a single attention head.
            rope_style: Rotary embedding layout style.
            index_head_dim: Per-head dimension of the index queries and keys.
            block_size: Number of tokens in one block.
            num_blocks: Maximum number of blocks selected per query, including its current block.
            rope_dim: Dimension of the RoPE sub-vector. If ``None``, RoPE is applied to ``head_dim``.
            qk_norm_eps: Epsilon for optional Q and K RMSNorm.
            sdpa_backend: Configuration for the dense SDPA backend.
        """
        super().__init__()
        self._scaling = head_dim**-0.5
        self.projections = GroupedQueryProjections(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            qk_norm_eps=qk_norm_eps,
            rope_style=rope_style,
            rope_dim=rope_dim,
        )
        self.indexer = MiniMaxBlockIndexer(
            hidden_size=hidden_size,
            num_key_value_heads=num_key_value_heads,
            head_dim=index_head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
        )
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.kernel: SdpaBackend[None, None] = build_sdpa_backend(sdpa_backend)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> SparseAttentionOutput:
        """Computes MiniMax Sparse Attention.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the per-KV-group token-level KL loss.
            indexer_warmup: If ``True``, attends densely and computes the full-history KL loss.

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``.
        """
        need_loss = return_indexer_loss or indexer_warmup
        routing = self.indexer.route(
            hidden_states.detach(),
            varlen,
            need_state=need_loss,
            select=not indexer_warmup,
        )

        q, k, v = self.projections(hidden_states, position_embeddings)
        attn = sparse_attend(q, k, v, routing.indices, varlen, self._scaling, self.kernel).flatten(2)
        output = self.o_proj(attn)

        loss = self.indexer.compute_loss(routing, q.detach(), k.detach(), self._scaling, varlen) if need_loss else None
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes the full-history dense KL loss for indexer warm-up without returning output.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch, query positions and KV groups.

        Raises:
            RuntimeError: If warm-up execution fails to produce an indexer loss.
        """
        result = self(hidden_states, position_embeddings, varlen, indexer_warmup=True)
        if result.indexer_loss is None:
            raise RuntimeError("MiniMax indexer_warmup did not produce an indexer loss.")
        return result.indexer_loss

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.projections.reset_parameters()
        self.indexer.reset_parameters()
        self.o_proj.reset_parameters()
