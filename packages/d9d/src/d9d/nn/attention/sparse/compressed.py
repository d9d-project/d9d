from contextlib import nullcontext
from itertools import pairwise

import torch
import torch.nn.functional as F
from d9d_kernel.sparse_attention import compressed_attention, lightning_index_scores, selected_dots
from torch import nn

from ...late_init import ModuleLateInit
from ...normalization import RMSNorm
from ...positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from ..types import VarlenMetadata
from .attend import chunk_size_for, detached_projections, kl_divergence_from_target, run_chunked_loss
from .types import SparseAttentionOutput

_CSA_RATIO = 4
_HCA_RATIO = 128


def _document_slices(cuts: list[int]) -> list[slice]:
    return [slice(start, end) for start, end in pairwise(cuts) if end > start]


def _rotate_trailing(
    rope: RotaryEmbeddingApplicator,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    width = cos.shape[-1]
    if width == 0 or x.numel() == 0:
        return x
    prefix, tail = x.split([x.shape[-1] - width, width], dim=-1)
    if tail.ndim == 3:
        rotated = rope.rotate(tail.unsqueeze(2), cos.to(x.dtype), sin.to(x.dtype)).squeeze(2)
    else:
        rotated = rope.rotate(tail, cos.to(x.dtype), sin.to(x.dtype))
    return torch.cat([prefix, rotated], dim=-1)


class TokenCompressor(nn.Module, ModuleLateInit):
    """Learned gated pooling of fixed-size token windows into compressed KV summaries."""

    def __init__(self, hidden_size: int, head_dim: int, ratio: int, norm_eps: float, *, overlap: bool) -> None:
        """Constructs the ``TokenCompressor`` object.

        Args:
            hidden_size: Model hidden dimension.
            head_dim: Output dimension of each compressed summary vector.
            ratio: Number of tokens per compressed summary window.
            norm_eps: Epsilon for the post-pooling RMSNorm.
            overlap: If ``True``, each window pools the previous window's first half-channels and
                the current window's second half-channels (used by CSA).

        Raises:
            ValueError: If any dimension or ``ratio`` is not positive.
        """
        super().__init__()
        if min(hidden_size, head_dim, ratio) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), head_dim ({head_dim}) and ratio ({ratio}) must be positive."
            )
        self._ratio = ratio
        self._overlap = overlap
        width = 2 * head_dim if overlap else head_dim
        self.values = nn.Linear(hidden_size, width, bias=False)
        self.gates = nn.Linear(hidden_size, width, bias=False)
        self.position_bias = nn.Parameter(torch.empty(ratio, width))
        self.norm = RMSNorm(head_dim, eps=norm_eps)
        self.rope = RotaryEmbeddingApplicator(style=RotaryEmbeddingStyle.INTERLEAVED)

    @property
    def ratio(self) -> int:
        """Number of tokens pooled per compressed summary."""
        return self._ratio

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Projects full-sequence value and gate tensors once before per-document pooling.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.

        Returns:
            Tuple ``(values, gates)`` of shape ``(batch, seq_len, width)``.
        """
        return self.values(hidden_states), self.gates(hidden_states)

    def _window_overlap(self, tensor: torch.Tensor, pad_value: float) -> torch.Tensor:
        if not self._overlap:
            return tensor
        previous, current = tensor.chunk(2, dim=-1)
        previous = F.pad(previous, (0, 0, 0, 0, 1, 0), value=pad_value)[:, :-1]
        return torch.cat([previous, current], dim=2)

    def _pool_window(self, values: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        dtype = values.dtype
        num_rows = values.shape[1] // self._ratio
        used = num_rows * self._ratio
        with torch.autocast(device_type=values.device.type, enabled=False):
            values = values[:, :used].float().unflatten(1, (num_rows, self._ratio))
            gates = gates[:, :used].float().unflatten(1, (num_rows, self._ratio)) + self.position_bias.float()
            window_values = self._window_overlap(values, 0.0)
            window_logits = self._window_overlap(gates, -torch.inf)
            return (window_values * window_logits.softmax(dim=2)).sum(dim=2).to(dtype)

    def compress_segments(
        self,
        values: torch.Tensor,
        gates: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cuts: list[int],
    ) -> list[torch.Tensor]:
        """Pools, normalizes and rotates compressed summaries for every document in one batched norm call.

        Args:
            values: Full-sequence projected values. Shape: ``(batch, seq_len, width)``.
            gates: Full-sequence projected gates. Shape: ``(batch, seq_len, width)``.
            cos: Full-sequence cosine rotary embeddings.
            sin: Full-sequence sine rotary embeddings.
            cuts: Document boundary offsets (e.g. ``[0, seq_len]`` or ``varlen.cu_seqlens.tolist()``).

        Returns:
            List of compressed summary tensors, one per non-empty document in ``cuts``.
        """
        summaries: list[torch.Tensor] = []
        cos_parts: list[torch.Tensor] = []
        sin_parts: list[torch.Tensor] = []
        for doc in _document_slices(cuts):
            # Keep zero-row pools in the graph so every rank contributes compressor gradients.
            pooled = self._pool_window(values[:, doc], gates[:, doc])
            summaries.append(pooled)
            positions = slice(doc.start, doc.start + pooled.shape[1] * self._ratio, self._ratio)
            cos_parts.append(cos[:, positions])
            sin_parts.append(sin[:, positions])

        if not summaries:
            # Keep the normalization call aligned across ranks even for an empty packed row.
            self.norm(self._pool_window(values[:, :0], gates[:, :0]))
            return []

        normalized = self.norm(torch.cat(summaries, dim=1))
        rotated = _rotate_trailing(self.rope, normalized, torch.cat(cos_parts, dim=1), torch.cat(sin_parts, dim=1))
        return list(rotated.split([part.shape[1] for part in summaries], dim=1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Projects and pools a single document into compressed summaries.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, doc_len, hidden_size)``.
            cos: Cosine rotary embeddings.
            sin: Sine rotary embeddings.

        Returns:
            Compressed summaries. Shape: ``(batch, doc_len // ratio, head_dim)``.
        """
        values, gates = self.project(hidden_states)
        seq_len = hidden_states.shape[1]
        if seq_len == 0:
            return self.norm(self._pool_window(values, gates))
        return self.compress_segments(values, gates, cos, sin, [0, seq_len])[0]

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.values.reset_parameters()
        self.gates.reset_parameters()
        nn.init.zeros_(self.position_bias)
        self.norm.reset_parameters()


def _select_compressed_indices(
    index_queries: torch.Tensor,
    index_keys: torch.Tensor,
    gates: torch.Tensor,
    top_k: int,
    ratio: int,
) -> torch.Tensor:
    batch, seq_len, _, _ = index_queries.shape
    comp_len = index_keys.shape[1]
    count = min(top_k, comp_len)
    out = torch.full((batch, seq_len, count), -1, device=index_queries.device, dtype=torch.int32)
    if batch == 0 or seq_len == 0 or count == 0:
        return out

    chunk = chunk_size_for(batch, comp_len)
    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        width = min(comp_len, end // ratio)
        if width == 0:
            continue
        scores = lightning_index_scores(
            index_queries, index_keys, gates, start=start, rows=end - start, width=width, ratio=ratio, scale=1.0
        )
        num_selected = min(count, width)
        values, ids = scores.topk(num_selected, dim=-1, sorted=False)
        out[:, start:end, :num_selected] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
    return out


@torch.no_grad()
def _teacher_distribution(
    queries: torch.Tensor,
    *,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    positions: torch.Tensor,
    local_offsets: torch.Tensor,
    block_ids: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes the teacher distribution over compressed summaries for one query chunk.

    Returns:
        The normalized summary probabilities and the mask of visible summaries.
    """
    batch, rows, heads, _ = queries.shape
    local_ids = (positions[:, None] + local_offsets).expand(batch, -1, -1)
    local_logits = selected_dots(queries, local_kv.unsqueeze(2), local_ids) * scale
    local_logits = local_logits.masked_fill(local_ids.unsqueeze(2) < 0, -torch.inf)

    completed = (positions + 1) // _CSA_RATIO
    if block_ids is None:
        blocks = torch.arange(compressed_kv.shape[1], device=queries.device, dtype=positions.dtype)
        visible = (blocks < completed[:, None]).expand(batch, -1, -1)
        block_logits = torch.einsum("brhd,bkd->brhk", queries.float(), compressed_kv.float())
    else:
        visible = (block_ids >= 0) & (block_ids < completed[None, :, None])
        block_logits = selected_dots(queries, compressed_kv.unsqueeze(2), block_ids)
    block_logits = (block_logits * scale).masked_fill(~visible.unsqueeze(2), -torch.inf)

    # Normalize each head over all keys before pooling its probability mass on summaries.
    sink_logits = sink.float().view(1, 1, heads, 1).expand(batch, rows, -1, -1)
    logits = torch.cat([local_logits, block_logits, sink_logits], dim=-1)
    mass = logits.softmax(dim=-1)[..., local_offsets.numel() : -1].sum(dim=2)
    target = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return target, visible


class CompressedIndexer(nn.Module, ModuleLateInit):
    """Compressed-summary indexer used by DeepSeek Compressed Sparse Attention (CSA)."""

    def __init__(
        self,
        hidden_size: int,
        query_rank: int,
        num_heads: int,
        head_dim: int,
        top_k: int,
        norm_eps: float = 1e-6,
    ) -> None:
        """Constructs the ``CompressedIndexer`` object.

        Args:
            hidden_size: Model hidden dimension.
            query_rank: Width of the normalized query latent.
            num_heads: Number of indexer heads.
            head_dim: Per-head dimension of indexer queries and compressed keys.
            top_k: Number of compressed summaries selected per query.
            norm_eps: Epsilon for the key compressor RMSNorm.

        Raises:
            ValueError: If any dimension or ``top_k`` is not positive.
        """
        super().__init__()
        if min(hidden_size, query_rank, num_heads, head_dim, top_k) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), query_rank ({query_rank}), num_heads ({num_heads}), "
                f"head_dim ({head_dim}) and top_k ({top_k}) must be positive."
            )
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._top_k = top_k
        self._gate_scale = (num_heads * head_dim) ** -0.5

        self.query = nn.Linear(query_rank, num_heads * head_dim, bias=False)
        self.gate = nn.Linear(hidden_size, num_heads, bias=False)
        self.keys = TokenCompressor(hidden_size, head_dim, _CSA_RATIO, norm_eps, overlap=True)
        self.rope = RotaryEmbeddingApplicator(style=RotaryEmbeddingStyle.INTERLEAVED)

    @property
    def top_k(self) -> int:
        """Number of compressed summaries selected per query."""
        return self._top_k

    def project(
        self,
        hidden_states: torch.Tensor,
        query_latent: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs all linear projections once across the full sequence for FSDP symmetry.

        Args:
            hidden_states: Detached hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            query_latent: Detached query latent. Shape: ``(batch, seq_len, query_rank)``.
            cos: Detached cosine rotary embeddings.
            sin: Detached sine rotary embeddings.

        Returns:
            Tuple ``(index_queries, gates, key_values, key_gates)``.
        """
        raw_queries = self.query(query_latent).unflatten(-1, (self._num_heads, self._head_dim))
        index_queries = _rotate_trailing(self.rope, raw_queries, cos, sin)
        gates = self.gate(hidden_states) * self._gate_scale
        key_values, key_gates = self.keys.project(hidden_states)
        return index_queries, gates, key_values, key_gates

    def route_and_loss(
        self,
        index_queries: torch.Tensor,
        gates: torch.Tensor,
        index_keys: torch.Tensor,
        main_q: torch.Tensor,
        local_kv: torch.Tensor,
        compressed_kv: torch.Tensor,
        sink: torch.Tensor,
        window: int,
        scale: float,
        *,
        with_loss: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Selects compressed summaries for one document and optionally computes the KL sum.

        Args:
            index_queries: Rotated indexer queries for one document.
            gates: Per-head indexer gates for one document.
            index_keys: Compressed indexer keys for one document.
            main_q: Detached main-attention queries.
            local_kv: Detached local shared KV.
            compressed_kv: Detached compressed shared KV.
            sink: Detached per-head sink logits.
            window: Local sliding window size.
            scale: Main attention logit scale.
            with_loss: Whether to compute the summed KL divergence over the document's queries.

        Returns:
            Tuple ``(indices_or_none, kl_sum_scalar)``.
        """
        comp_len = compressed_kv.shape[1]
        indices = None
        if comp_len > self._top_k:
            indices = _select_compressed_indices(
                index_queries.detach(), index_keys.detach(), gates.detach(), self._top_k, _CSA_RATIO
            )
        if not with_loss:
            return indices, index_queries.new_zeros((), dtype=torch.float32)
        if comp_len == 0:
            # Empty slices produce exact zeros and keep all three projections in backward.
            loss = index_queries[:, :0].float().sum() + gates[:, :0].float().sum() + index_keys.float().sum()
            return indices, loss

        batch, seq_len, main_heads, _ = main_q.shape
        width = window + min(comp_len, self._top_k)
        chunk = chunk_size_for(batch, max(main_heads, self._num_heads) * width)
        offsets = torch.arange(1 - window, 1, device=main_q.device, dtype=torch.int32)

        def _chunk(
            start: int, end: int, queries: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor
        ) -> torch.Tensor:
            with torch.autocast(device_type=queries.device.type, enabled=False):
                block_ids = None if indices is None else indices[:, start:end]
                target, visible = _teacher_distribution(
                    main_q[:, start:end],
                    local_kv=local_kv,
                    compressed_kv=compressed_kv,
                    sink=sink,
                    positions=torch.arange(start, end, device=queries.device, dtype=torch.int32),
                    local_offsets=offsets,
                    block_ids=block_ids,
                    scale=scale,
                )

                if block_ids is None:
                    dots = torch.einsum("brhd,bkd->brhk", queries[:, start:end].float(), keys.float())
                else:
                    dots = selected_dots(queries[:, start:end], keys.unsqueeze(2), block_ids)
                scores = (dots.relu() * weights[:, start:end].float().unsqueeze(-1)).sum(dim=2)
                return kl_divergence_from_target(scores.masked_fill(~visible, -torch.inf), target)

        inputs = (index_queries, index_keys, gates)
        kl_sum = run_chunked_loss(seq_len, chunk, _chunk, inputs, index_queries.device)
        return indices, kl_sum

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.query.reset_parameters()
        self.gate.reset_parameters()
        self.keys.reset_parameters()


class _CompressedAttentionBase(nn.Module, ModuleLateInit):
    """Shared projections, compressor and grouped low-rank output path for CSA and HCA."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        query_rank: int,
        output_groups: int,
        output_rank: int,
        *,
        compress_ratio: int,
        overlap: bool,
        window_size: int,
        norm_eps: float,
    ) -> None:
        super().__init__()
        if (
            min(hidden_size, num_heads, head_dim, query_rank, output_groups, output_rank) < 1
            or window_size < 0
            or num_heads % output_groups != 0
        ):
            raise ValueError(
                f"All dimensions must be positive, window_size ({window_size}) non-negative, "
                f"and output_groups ({output_groups}) must divide num_heads ({num_heads})."
            )
        self._ratio = compress_ratio
        self._window = window_size
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._eps = norm_eps
        self._groups = output_groups
        self._scaling = head_dim**-0.5

        self.query_down = nn.Linear(hidden_size, query_rank, bias=False)
        self.query_norm = RMSNorm(query_rank, eps=norm_eps)
        self.query_up = nn.Linear(query_rank, num_heads * head_dim, bias=False)
        self.local_kv = nn.Linear(hidden_size, head_dim, bias=False)
        self.kv_norm = RMSNorm(head_dim, eps=norm_eps)
        self.compressor = TokenCompressor(hidden_size, head_dim, compress_ratio, norm_eps, overlap=overlap)
        self.sink = nn.Parameter(torch.empty(num_heads))
        self.output_down = nn.Parameter(torch.empty(output_groups, output_rank, num_heads * head_dim // output_groups))
        self.output_up = nn.Linear(output_groups * output_rank, hidden_size, bias=False)
        self.rope = RotaryEmbeddingApplicator(style=RotaryEmbeddingStyle.INTERLEAVED)

    def _project_all(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cuts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        cos32 = position_embeddings[0].float()
        sin32 = position_embeddings[1].float()
        # KV also supplies values, so apply both YaRN scale factors to the queries.
        yarn_scale = torch.hypot(cos32, sin32).clamp_min(1e-12)
        unit_cos = cos32 / yarn_scale
        unit_sin = sin32 / yarn_scale

        latent = self.query_norm(self.query_down(hidden_states))
        q_raw = self.query_up(latent).unflatten(-1, (self._num_heads, self._head_dim))
        q_normed = F.rms_norm(q_raw, (self._head_dim,), eps=self._eps)
        q = _rotate_trailing(self.rope, q_normed, cos32 * yarn_scale, sin32 * yarn_scale)
        local = _rotate_trailing(self.rope, self.kv_norm(self.local_kv(hidden_states)), unit_cos, unit_sin)
        values, gates = self.compressor.project(hidden_states)
        summaries = self.compressor.compress_segments(values, gates, unit_cos, unit_sin, cuts)
        return latent, q, local, summaries, (unit_cos, unit_sin)

    def _project_output(self, parts: list[torch.Tensor], unit_rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        attn = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        unit_cos, unit_sin = unit_rope
        derotated = _rotate_trailing(self.rope, attn, unit_cos, -unit_sin)
        grouped = derotated.flatten(2).unflatten(-1, (self._groups, -1))
        down = torch.einsum("bsgd,grd->bsgr", grouped, self.output_down.to(grouped.dtype)).flatten(2)
        return self.output_up(down)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.query_down.reset_parameters()
        self.query_norm.reset_parameters()
        self.query_up.reset_parameters()
        self.local_kv.reset_parameters()
        self.kv_norm.reset_parameters()
        self.compressor.reset_parameters()
        self.output_up.reset_parameters()
        nn.init.zeros_(self.sink)
        bound = self.output_down.shape[-1] ** -0.5
        nn.init.uniform_(self.output_down, -bound, bound)


class CompressedSparseAttention(_CompressedAttentionBase):
    """DeepSeek-V4 Compressed Sparse Attention (CSA, 4x overlapping compression with learned indexer)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        query_rank: int,
        output_groups: int,
        output_rank: int,
        *,
        window_size: int = 128,
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_top_k: int = 512,
        norm_eps: float = 1e-6,
    ) -> None:
        """Constructs the ``CompressedSparseAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_heads: Number of query heads sharing one KV head.
            head_dim: Per-head dimension of queries and shared KV.
            query_rank: Rank of the query low-rank path.
            output_groups: Number of head groups in the grouped low-rank output projection.
            output_rank: Output bottleneck rank per head group.
            window_size: Number of recent local tokens attended to without compression.
            index_n_heads: Number of compressed indexer heads.
            index_head_dim: Per-head dimension of the compressed indexer.
            index_top_k: Number of compressed summaries selected per query.
            norm_eps: Epsilon for RMSNorm layers.
        """
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            query_rank=query_rank,
            output_groups=output_groups,
            output_rank=output_rank,
            compress_ratio=_CSA_RATIO,
            overlap=True,
            window_size=window_size,
            norm_eps=norm_eps,
        )
        self.indexer = CompressedIndexer(
            hidden_size=hidden_size,
            query_rank=query_rank,
            num_heads=index_n_heads,
            head_dim=index_head_dim,
            top_k=index_top_k,
            norm_eps=norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
    ) -> SparseAttentionOutput:
        """Computes Compressed Sparse Attention across a batch or packed row.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` interleaved rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.
            return_indexer_loss: If ``True``, computes the auxiliary compressed indexer KL loss.

        Returns:
            ``SparseAttentionOutput`` with ``output`` and optional ``indexer_loss``.
        """
        batch, seq_len, _ = hidden_states.shape
        cuts = [0, seq_len] if varlen is None else varlen.cu_seqlens.tolist()
        documents = _document_slices(cuts)
        latent, q, local, summaries, unit_rope = self._project_all(hidden_states, position_embeddings, cuts)

        # Project and normalize indexer keys once on the full packed sequence for FSDP collective symmetry.
        with nullcontext() if return_indexer_loss else detached_projections(hidden_states.device):
            cos, sin = (embedding.detach() for embedding in position_embeddings)
            index_queries, gates, key_values, key_gates = self.indexer.project(
                hidden_states.detach(), latent.detach(), cos, sin
            )
            index_keys = self.indexer.keys.compress_segments(key_values, key_gates, cos, sin, cuts)

        attn_parts: list[torch.Tensor] = []
        total_kl = index_queries.new_zeros((), dtype=torch.float32)
        if not documents and return_indexer_loss:
            total_kl = (
                index_queries.float().sum() + gates.float().sum() + key_values.float().sum() + key_gates.float().sum()
            )

        for doc, summary, keys in zip(documents, summaries, index_keys, strict=True):
            queries = q[:, doc]
            local_keys = local[:, doc]
            compressed_keys = summary.to(local_keys.dtype)
            indices, document_loss = self.indexer.route_and_loss(
                index_queries=index_queries[:, doc],
                gates=gates[:, doc],
                index_keys=keys.to(index_queries.dtype),
                main_q=queries.detach(),
                local_kv=local_keys.detach(),
                compressed_kv=compressed_keys.detach(),
                sink=self.sink.detach(),
                window=self._window,
                scale=self._scaling,
                with_loss=return_indexer_loss,
            )
            attn_seg = compressed_attention(
                queries,
                local_keys,
                compressed_keys,
                self.sink,
                window=self._window,
                ratio=self._ratio,
                indices=indices,
                scale=self._scaling,
            )
            attn_parts.append(attn_seg)
            if return_indexer_loss:
                total_kl = total_kl + document_loss

        output = self._project_output(attn_parts or [q], unit_rope)
        loss = total_kl / max(1, batch * seq_len) if return_indexer_loss else None
        return SparseAttentionOutput(output=output, indexer_loss=loss)

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        super().reset_parameters()
        self.indexer.reset_parameters()


class HierarchicalCompressedAttention(_CompressedAttentionBase):
    """DeepSeek-V4 Hierarchical Compressed Attention (HCA, 128x non-overlapping compression)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        query_rank: int,
        output_groups: int,
        output_rank: int,
        *,
        window_size: int = 128,
        norm_eps: float = 1e-6,
    ) -> None:
        """Constructs the ``HierarchicalCompressedAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_heads: Number of query heads sharing one KV head.
            head_dim: Per-head dimension of queries and shared KV.
            query_rank: Rank of the query low-rank path.
            output_groups: Number of head groups in the grouped low-rank output projection.
            output_rank: Output bottleneck rank per head group.
            window_size: Number of recent local tokens attended to without compression.
            norm_eps: Epsilon for RMSNorm layers.
        """
        super().__init__(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            query_rank=query_rank,
            output_groups=output_groups,
            output_rank=output_rank,
            compress_ratio=_HCA_RATIO,
            overlap=False,
            window_size=window_size,
            norm_eps=norm_eps,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes Hierarchical Compressed Attention across a batch or packed row.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            position_embeddings: Tuple ``(cos, sin)`` interleaved rotary embeddings.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Projected attention output. Shape: ``(batch, seq_len, hidden_size)``.
        """
        seq_len = hidden_states.shape[1]
        cuts = [0, seq_len] if varlen is None else varlen.cu_seqlens.tolist()
        documents = _document_slices(cuts)
        _, q, local, summaries, unit_rope = self._project_all(hidden_states, position_embeddings, cuts)
        attn_parts: list[torch.Tensor] = []

        for doc, summary in zip(documents, summaries, strict=True):
            attn_parts.append(
                compressed_attention(
                    q[:, doc],
                    local[:, doc],
                    summary.to(local.dtype),
                    self.sink,
                    window=self._window,
                    ratio=self._ratio,
                    indices=None,
                    scale=self._scaling,
                )
            )

        return self._project_output(attn_parts or [q], unit_rope)
