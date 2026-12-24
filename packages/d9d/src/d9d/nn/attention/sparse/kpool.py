from contextlib import nullcontext
from typing import NamedTuple

import torch
from d9d_kernel.sparse_attention import lightning_index_scores, selected_dots
from torch import nn

from ...late_init import ModuleLateInit
from ..types import VarlenMetadata
from .attend import chunk_size_for, detached_projections, kl_divergence_sum, run_chunked_loss
from .microblocks import MICROBLOCK_SIZE, Microblocks
from .types import IndexRouting


class _KPoolState(NamedTuple):
    queries: torch.Tensor
    pooled_keys: torch.Tensor
    weights: torch.Tensor
    blocks: torch.Tensor | None
    pool_tokens: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor


def _select_kpool_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    layout: Microblocks,
    num_blocks_budget: int,
    *,
    packed: bool,
) -> torch.Tensor:
    batch, seq_len, _, dim = q.shape
    num_blocks = layout.num_blocks
    count = min(num_blocks_budget, num_blocks)
    out = torch.full((batch, seq_len, count), -1, device=q.device, dtype=torch.int32)
    if batch == 0 or seq_len == 0 or count == 0:
        return out

    scale = dim**-0.5
    chunk = chunk_size_for(batch, num_blocks)

    for start in range(0, seq_len, chunk):
        end = min(seq_len, start + chunk)
        width = num_blocks if packed else min(num_blocks, end // MICROBLOCK_SIZE)
        if width == 0:
            continue
        scores = lightning_index_scores(
            q, k, weights, start=start, rows=end - start, width=width, ratio=MICROBLOCK_SIZE, scale=scale
        )

        if packed:
            cols = torch.arange(width, device=q.device)[None, :]
            valid_range = (cols >= layout.lo[start:end, None]) & (cols < layout.hi[start:end, None])
            scores = scores.masked_fill(~valid_range.unsqueeze(0), -torch.inf)

        k_take = min(count, width)
        values, ids = scores.topk(k_take, dim=-1, sorted=False)
        out[:, start:end, :k_take] = ids.to(torch.int32).masked_fill(values.isneginf(), -1)
    return out


class KPoolIndexer(nn.Module, ModuleLateInit):
    """Four-token KPool indexer with learned per-channel pooling gates and position bias.

    Ranks complete four-token microblocks using a learned softmax pooling over the four normalized
    keys in each block. Uses a learned four-token position bias instead of RoPE.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        top_k: int,
        query_width: int | None = None,
    ) -> None:
        """Constructs the ``KPoolIndexer`` object.

        Args:
            hidden_size: Model hidden dimension used to project keys, pooling gates and head weights.
            num_heads: Number of indexer heads.
            head_dim: Per-head dimension of indexer queries and pooled keys.
            top_k: Token budget for selected complete four-token blocks (positive multiple of 4).
            query_width: Input width for the query projection (such as the MLA query bottleneck).
                Defaults to ``hidden_size``.

        Raises:
            ValueError: If any dimension is non-positive or ``top_k`` is not a positive multiple of 4.
        """
        super().__init__()
        actual_query_width = hidden_size if query_width is None else query_width
        if min(hidden_size, actual_query_width, num_heads, head_dim) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), query_width ({actual_query_width}), num_heads ({num_heads}) "
                f"and head_dim ({head_dim}) must be positive."
            )
        if top_k < MICROBLOCK_SIZE or top_k % MICROBLOCK_SIZE != 0:
            raise ValueError(f"top_k ({top_k}) must be a positive multiple of {MICROBLOCK_SIZE}.")

        self._num_heads = num_heads
        self._head_dim = head_dim
        self._top_k = top_k
        self._weight_scale = num_heads**-0.5

        self.q_proj = nn.Linear(actual_query_width, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6)
        self.pool_gate = nn.Linear(hidden_size, head_dim, bias=False)
        self.position_bias = nn.Parameter(torch.empty(MICROBLOCK_SIZE, head_dim))
        self.weights_proj = nn.Linear(hidden_size, num_heads, bias=False)

    @property
    def top_k(self) -> int:
        """Number of tokens selected from complete four-token pools (multiple of 4)."""
        return self._top_k

    def forward(
        self,
        hidden_states: torch.Tensor,
        query_inputs: torch.Tensor,
        layout: Microblocks,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects indexer queries, learned four-token pooled keys and per-head weights.

        Args:
            hidden_states: Input tensor for keys, pooling gates and weights.
                Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Input tensor for indexer queries. Shape: ``(batch, seq_len, query_width)``.
            layout: Precomputed ``Microblocks`` layout for the sequence.

        Returns:
            Tuple ``(queries, pooled_keys, weights)`` sharing the projection dtype. Shapes:
            ``(batch, seq_len, num_heads, head_dim)``, ``(batch, num_blocks, head_dim)`` and
            ``(batch, seq_len, num_heads)``.
        """
        queries = self.q_proj(query_inputs).unflatten(-1, (self._num_heads, self._head_dim))
        token_keys = self.k_norm(self.k_proj(hidden_states)).to(queries.dtype)
        token_gates = self.pool_gate(hidden_states)
        weights = self.weights_proj(hidden_states).to(queries.dtype) * self._weight_scale

        # Empty gathers keep the pooling parameters in the graph for short documents.
        members = layout.members()
        gates = token_gates[:, members].float() + self.position_bias.float()
        pooled = (token_keys[:, members].float() * gates.softmax(dim=2)).sum(dim=2)
        return queries, pooled.to(queries.dtype), weights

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
        """Selects top-k complete four-token pools and expands them with each query's causal tail.

        Args:
            hidden_states: Detached hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            query_inputs: Detached query inputs. Shape: ``(batch, seq_len, query_width)``.
            position_embeddings: Unused by KPool (which uses learned four-token position bias).
            varlen: Segment boundaries of a concatenated row, or ``None``.
            need_state: If ``True``, retains differentiable projections for ``compute_loss``.
            select: If ``False``, skips selection (dense warm-up mode).

        Returns:
            ``IndexRouting`` with expanded token indices and optional ``_KPoolState``.
        """
        del position_embeddings
        layout = Microblocks.build(hidden_states.shape[1], hidden_states.device, varlen)
        ctx = nullcontext() if need_state else detached_projections(hidden_states.device)
        with ctx:
            queries, pooled_keys, weights = self(hidden_states, query_inputs, layout)

        if select:
            blocks = _select_kpool_blocks(
                queries.detach(),
                pooled_keys.detach(),
                weights.detach(),
                layout,
                self._top_k // MICROBLOCK_SIZE,
                packed=varlen is not None,
            )
            indices = layout.expand_blocks_with_tail(blocks)
            # The causal tail contributes to attention, but never to the pool-level loss.
            pool_tokens = indices[..., : blocks.shape[-1] * MICROBLOCK_SIZE]
        else:
            blocks = None
            indices = None
            pool_tokens = layout.members().flatten().to(torch.int32)

        state = None
        if need_state:
            state = _KPoolState(queries, pooled_keys, weights, blocks, pool_tokens, layout.lo, layout.hi)
        return IndexRouting(indices=indices, state=state, is_warmup=not select)

    def compute_loss(
        self,
        routing: IndexRouting,
        teacher_q: torch.Tensor,
        teacher_k: torch.Tensor,
        attention_scale: float,
        varlen: VarlenMetadata | None,
    ) -> torch.Tensor:
        """Computes pool-level KL distillation from the detached teacher attention distribution.

        Args:
            routing: Routing payload produced by ``route(..., need_state=True)``.
            teacher_q: Detached main-attention queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            teacher_k: Detached main-attention keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            attention_scale: Softmax scale of the main attention.
            varlen: Segment boundaries of a concatenated row, or ``None``.

        Returns:
            Scalar fp32 KL divergence averaged over batch and query positions.

        Raises:
            ValueError: If ``routing.state`` is missing or invalid.
        """
        del varlen
        if not isinstance(routing.state, _KPoolState):
            raise ValueError("routing.state must be a KPool state produced by KPoolIndexer.route().")
        queries, pooled_keys, weights, blocks, pool_tokens, lo, hi = routing.state
        batch, seq_len, teacher_heads, _ = teacher_q.shape
        count = pooled_keys.shape[1] if blocks is None else blocks.shape[-1]
        if batch == 0 or seq_len == 0 or count == 0:
            return queries[:, :0].float().sum() + pooled_keys[:, :0].float().sum() + weights[:, :0].float().sum()

        index_scale = self._head_dim**-0.5
        chunk = chunk_size_for(batch, count * max(teacher_heads * MICROBLOCK_SIZE, self._num_heads))

        def _chunk(start: int, end: int, q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            if blocks is None:
                # Warm-up scores every pool, masking incomplete and out-of-document pools.
                columns = torch.arange(count, device=q.device, dtype=torch.int32)
                invalid = (columns < lo[start:end, None]) | (columns >= hi[start:end, None])
                ids = columns.masked_fill(invalid, -1).expand(batch, -1, -1)
                tokens = pool_tokens.expand(batch, end - start, -1)
            else:
                ids = blocks[:, start:end]
                tokens = pool_tokens[:, start:end]

            with torch.autocast(device_type=q.device.type, enabled=False):
                with torch.no_grad():
                    logits = selected_dots(teacher_q[:, start:end], teacher_k, tokens) * attention_scale
                    teacher = logits.unflatten(-1, (count, MICROBLOCK_SIZE)).logsumexp(dim=-1)
                    teacher = teacher.masked_fill(ids[:, :, None, :] < 0, -torch.inf).transpose(1, 2)

                dots = selected_dots(q[:, start:end], k, ids)
                scores = ((dots * index_scale).relu() * w[:, start:end].float().unsqueeze(-1)).sum(dim=2)
                return kl_divergence_sum(scores.masked_fill(ids < 0, -torch.inf), teacher)

        total = run_chunked_loss(seq_len, chunk, _chunk, (queries, pooled_keys.unsqueeze(2), weights), queries.device)
        return total / (batch * seq_len)

    def reset_parameters(self) -> None:
        """Resets module parameters with uniform initial four-token pooling weights."""
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.k_norm.reset_parameters()
        self.weights_proj.reset_parameters()
        nn.init.zeros_(self.pool_gate.weight)
        nn.init.zeros_(self.position_bias)
