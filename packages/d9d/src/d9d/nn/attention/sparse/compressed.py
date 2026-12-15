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
from .attend import chunk_size_for, detached_projections, run_chunked_loss
from .types import SparseAttentionOutput

_CSA_RATIO = 4
_HCA_RATIO = 128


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
        self._head_dim = head_dim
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
        previous = F.pad(previous[:, :-1], (0, 0, 0, 0, 1, 0), value=pad_value)
        return torch.cat([previous, current], dim=2)

    def _pool_window(self, values: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        num_rows = values.shape[1] // self._ratio
        if num_rows == 0:
            return values.new_empty((values.shape[0], 0, self._head_dim))
        used = num_rows * self._ratio
        with torch.autocast(device_type=values.device.type, enabled=False):
            val = values[:, :used].float().unflatten(1, (num_rows, self._ratio))
            gate = gates[:, :used].float().unflatten(1, (num_rows, self._ratio)) + self.position_bias.float()
            w_val = self._window_overlap(val, 0.0)
            w_gate = self._window_overlap(gate, -torch.inf)
            return (w_val * w_gate.softmax(dim=2)).sum(dim=2).to(values.dtype)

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
        pooled_list: list[torch.Tensor] = []
        cos_list: list[torch.Tensor] = []
        sin_list: list[torch.Tensor] = []
        counts: list[int] = []
        for start, end in pairwise(cuts):
            if end <= start:
                continue
            pooled = self._pool_window(values[:, start:end], gates[:, start:end])
            n_rows = pooled.shape[1]
            counts.append(n_rows)
            if n_rows > 0:
                used = n_rows * self._ratio
                pooled_list.append(pooled)
                cos_list.append(cos[:, start : start + used : self._ratio])
                sin_list.append(sin[:, start : start + used : self._ratio])

        if not pooled_list:
            # Run zero-row RMSNorm so independently sharded FSDP modules still execute symmetrically.
            empty = self.norm(values.new_empty((values.shape[0], 0, self._head_dim)))
            return [empty for _ in counts]

        normed_all = self.norm(torch.cat(pooled_list, dim=1))
        rotated_all = _rotate_trailing(self.rope, normed_all, torch.cat(cos_list, dim=1), torch.cat(sin_list, dim=1))
        result: list[torch.Tensor] = []
        offset = 0
        for n_rows in counts:
            result.append(rotated_all[:, offset : offset + n_rows])
            offset += n_rows
        return result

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
        val, gate = self.project(hidden_states)
        seq_len = hidden_states.shape[1]
        if seq_len == 0:
            return self.norm(val.new_empty((val.shape[0], 0, self._head_dim)))
        return self.compress_segments(val, gate, cos, sin, [0, seq_len])[0]

    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.values.reset_parameters()
        self.gates.reset_parameters()
        nn.init.zeros_(self.position_bias)
        self.norm.reset_parameters()


def _select_compressed_indices(
    qi: torch.Tensor,
    ki: torch.Tensor,
    gates: torch.Tensor,
    top_k: int,
    ratio: int,
) -> torch.Tensor:
    batch, seq_len, _, _ = qi.shape
    comp_len = ki.shape[1]
    count = min(top_k, comp_len)
    out = torch.full((batch, seq_len, count), -1, device=qi.device, dtype=torch.int32)
    if batch == 0 or seq_len == 0 or count == 0:
        return out

    chunk = chunk_size_for(batch, comp_len)
    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        width = min(comp_len, end // ratio)
        if width == 0:
            continue
        scores = lightning_index_scores(
            qi, ki, gates, start=start, rows=end - start, width=width, ratio=ratio, scale=1.0
        )
        k_take = min(count, width)
        values, ids = scores.topk(k_take, dim=-1, sorted=False)
        out[:, start:end, :k_take] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
    return out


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
            Tuple ``(qi, gates, key_values, key_gates)``.
        """
        qi_raw = self.query(query_latent).unflatten(-1, (self._num_heads, self._head_dim))
        qi = _rotate_trailing(self.rope, qi_raw, cos, sin)
        gates = self.gate(hidden_states) * self._gate_scale
        key_val, key_gate = self.keys.project(hidden_states)
        return qi, gates, key_val, key_gate

    def route_and_loss(
        self,
        qi: torch.Tensor,
        gates: torch.Tensor,
        ki: torch.Tensor,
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
            qi: Rotated indexer queries for one document.
            gates: Per-head indexer gates for one document.
            ki: Compressed indexer keys for one document.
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
        is_sparse = comp_len > self._top_k
        ids = (
            _select_compressed_indices(qi.detach(), ki.detach(), gates.detach(), self._top_k, _CSA_RATIO)
            if is_sparse
            else None
        )
        if not with_loss or comp_len == 0:
            return ids, qi.flatten()[:0].float().sum() + ki.flatten()[:0].float().sum()

        batch, seq_len, main_heads, _ = main_q.shape
        per_query = max(main_heads, self._num_heads) * (window + (self._top_k if is_sparse else comp_len))
        chunk = chunk_size_for(batch, per_query)
        sink_vec = sink.detach().float().view(1, 1, main_heads, 1)
        ki_4d = ki.unsqueeze(2)
        comp_4d = compressed_kv.unsqueeze(2)
        local_4d = local_kv.unsqueeze(2)

        def _chunk(start: int, end: int, q_all: torch.Tensor, k_all: torch.Tensor, g_all: torch.Tensor) -> torch.Tensor:
            with torch.autocast(device_type=q_all.device.type, enabled=False):
                rows = end - start
                q_pos = torch.arange(start, end, device=q_all.device, dtype=torch.int32)
                visible = (q_pos + 1) // _CSA_RATIO

                with torch.no_grad():
                    loc_offsets = torch.arange(window, device=q_all.device, dtype=torch.int32)
                    loc_ids = (q_pos[:, None] - window + 1 + loc_offsets[None, :]).unsqueeze(0).expand(batch, -1, -1)
                    loc_valid = (loc_ids >= 0) & (loc_ids < seq_len)
                    loc_logits = (selected_dots(main_q[:, start:end], local_4d, loc_ids) * scale).masked_fill(
                        ~loc_valid.unsqueeze(2), -torch.inf
                    )

                    if ids is not None:
                        c_ids = ids[:, start:end]
                        c_valid = (c_ids >= 0) & (c_ids < visible[None, :, None])
                        c_logits = (selected_dots(main_q[:, start:end], comp_4d, c_ids) * scale).masked_fill(
                            ~c_valid.unsqueeze(2), -torch.inf
                        )
                    else:
                        c_ids = None
                        c_pos = torch.arange(comp_len, device=q_all.device, dtype=torch.int32)[None, :]
                        c_valid = (c_pos < visible[:, None]).unsqueeze(0).expand(batch, -1, -1)
                        c_logits = (
                            torch.einsum("brhd,bkd->brhk", main_q[:, start:end].float(), compressed_kv.float()) * scale
                        ).masked_fill(~c_valid.unsqueeze(2), -torch.inf)

                    sink_col = sink_vec.expand(batch, rows, main_heads, 1)
                    all_logits = torch.cat([loc_logits, c_logits, sink_col], dim=-1)
                    comp_probs = all_logits.softmax(dim=-1)[..., window:-1]
                    mass = comp_probs.sum(dim=2)
                    target = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-30)

                if c_ids is not None:
                    s_dots = selected_dots(q_all[:, start:end], k_all, c_ids)
                else:
                    s_dots = torch.einsum("brhd,bkd->brhk", q_all[:, start:end].float(), ki.float())
                scores = (F.relu(s_dots) * g_all[:, start:end].float().unsqueeze(-1)).sum(dim=2)
                empty = ~c_valid.any(dim=-1, keepdim=True)
                log_p = scores.masked_fill(~c_valid, -torch.inf).masked_fill(empty, 0.0).log_softmax(dim=-1)
                return (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum()

        kl_sum = run_chunked_loss(seq_len, chunk, _chunk, (qi, ki_4d, gates), qi.device)
        return ids, kl_sum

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cos32 = position_embeddings[0].float()
        sin32 = position_embeddings[1].float()
        yarn_scale = torch.hypot(cos32, sin32).clamp_min(1e-12)
        unit_cos = cos32 / yarn_scale
        unit_sin = sin32 / yarn_scale

        latent = self.query_norm(self.query_down(hidden_states))
        q_raw = self.query_up(latent).unflatten(-1, (self._num_heads, self._head_dim))
        q_normed = F.rms_norm(q_raw, (self._head_dim,), eps=self._eps)
        q = _rotate_trailing(self.rope, q_normed, cos32 * yarn_scale, sin32 * yarn_scale)
        local = _rotate_trailing(self.rope, self.kv_norm(self.local_kv(hidden_states)), unit_cos, unit_sin)
        comp_val, comp_gate = self.compressor.project(hidden_states)
        return latent, q, local, comp_val, comp_gate, unit_cos, unit_sin

    def _project_output(self, attn: torch.Tensor, unit_cos: torch.Tensor, unit_sin: torch.Tensor) -> torch.Tensor:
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
        cos, sin = position_embeddings
        latent, q, local, comp_val, comp_gate, unit_cos, unit_sin = self._project_all(
            hidden_states, position_embeddings
        )

        cuts = [0, seq_len] if varlen is None else varlen.cu_seqlens.tolist()
        non_empty_cuts = [(start, end) for start, end in pairwise(cuts) if end > start]
        comp_segs = self.compressor.compress_segments(comp_val, comp_gate, unit_cos, unit_sin, cuts)

        # Project and normalize indexer keys once on the full packed sequence for FSDP collective symmetry.
        with nullcontext() if return_indexer_loss else detached_projections(hidden_states.device):
            qi_all, gates_all, ki_val, ki_gate = self.indexer.project(
                hidden_states.detach(), latent.detach(), cos.detach(), sin.detach()
            )
            ki_segs = self.indexer.keys.compress_segments(ki_val, ki_gate, cos.detach(), sin.detach(), cuts)

        attn_parts: list[torch.Tensor] = []
        total_kl = qi_all.flatten()[:0].float().sum() + ki_val.flatten()[:0].float().sum()

        for (start, end), comp_raw, ki_raw in zip(non_empty_cuts, comp_segs, ki_segs, strict=True):
            q_seg = q[:, start:end]
            local_seg = local[:, start:end]
            comp_seg = comp_raw.to(local_seg.dtype)
            ki_seg = ki_raw.to(qi_all.dtype)
            ids, seg_kl = self.indexer.route_and_loss(
                qi_all[:, start:end],
                gates_all[:, start:end],
                ki_seg,
                q_seg.detach(),
                local_seg.detach(),
                comp_seg.detach(),
                self.sink.detach(),
                self._window,
                self._scaling,
                with_loss=return_indexer_loss,
            )
            attn_seg = compressed_attention(
                q_seg,
                local_seg,
                comp_seg,
                self.sink,
                window=self._window,
                ratio=self._ratio,
                indices=ids,
                scale=self._scaling,
            )
            attn_parts.append(attn_seg)
            total_kl = total_kl + seg_kl

        attn_full = (
            attn_parts[0] if len(attn_parts) == 1 else (torch.cat(attn_parts, dim=1) if attn_parts else q[:, :0])
        )
        output = self._project_output(attn_full, unit_cos, unit_sin)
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
        _, q, local, comp_val, comp_gate, unit_cos, unit_sin = self._project_all(hidden_states, position_embeddings)
        cuts = [0, seq_len] if varlen is None else varlen.cu_seqlens.tolist()
        non_empty_cuts = [(start, end) for start, end in pairwise(cuts) if end > start]
        comp_segs = self.compressor.compress_segments(comp_val, comp_gate, unit_cos, unit_sin, cuts)
        attn_parts: list[torch.Tensor] = []

        for (start, end), comp_raw in zip(non_empty_cuts, comp_segs, strict=True):
            q_seg = q[:, start:end]
            local_seg = local[:, start:end]
            comp_seg = comp_raw.to(local_seg.dtype)
            attn_parts.append(
                compressed_attention(
                    q_seg,
                    local_seg,
                    comp_seg,
                    self.sink,
                    window=self._window,
                    ratio=self._ratio,
                    indices=None,
                    scale=self._scaling,
                )
            )

        attn_full = (
            attn_parts[0] if len(attn_parts) == 1 else (torch.cat(attn_parts, dim=1) if attn_parts else q[:, :0])
        )
        return self._project_output(attn_full, unit_cos, unit_sin)
