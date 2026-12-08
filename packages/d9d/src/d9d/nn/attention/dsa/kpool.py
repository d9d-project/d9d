from typing import NamedTuple

import torch
from d9d_kernel.compressed import select_compressed_blocks
from d9d_kernel.dsa.pooled_scores import pooled_teacher_logits, supports_pooled_teacher
from d9d_kernel.dsa.selected_kl import MAX_KL_KEYS, SelectedIndexerKL
from d9d_kernel.dsa.selected_scores import selected_dots, supports_selected_dots
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..selected import Microblocks
from .loss import kl_sum


class PoolSelection(NamedTuple):
    """The complete pools available to each query and the subset chosen during sparse training.

    Attributes:
        layout: The complete pools of four tokens and the range of pools each query can use.
        blocks: The IDs of the pools each query selects, with ``-1`` for an empty slot. If ``None``, each query uses
            every complete pool in its range. Shape: ``(batch, seq_len, num_selected)``.
    """

    layout: Microblocks
    blocks: torch.Tensor | None


class KPoolIndexer(nn.Module):
    """The GLM-style indexer that ranks pools of four normalized index keys, weighted per channel."""

    def __init__(self, hidden: int, query_width: int, heads: int, dim: int, top_k: int) -> None:
        """Constructs the ``KPoolIndexer`` object.

        Args:
            hidden: Model hidden dimension that the keys, pooling gates and head weights are projected from.
            query_width: Width of the input that the index queries are projected from.
            heads: Number of indexer heads.
            dim: Per-head dimension of the index queries and keys.
            top_k: Number of tokens each query selects. It must be a positive multiple of 4.

        Raises:
            ValueError: If ``heads`` or ``dim`` is not positive, or ``top_k`` is not a positive multiple of 4.
        """
        super().__init__()
        if min(heads, dim) < 1:
            raise ValueError(f"heads ({heads}) and dim ({dim}) must be positive.")
        if top_k < 4 or top_k % 4:
            raise ValueError(f"top_k ({top_k}) must be a positive multiple of 4.")
        self._top_k = top_k
        self.q_proj = nn.Linear(query_width, heads * dim, bias=False)
        self.k_proj = nn.Linear(hidden, dim, bias=False)
        self.k_norm = nn.LayerNorm(dim, eps=1e-6)
        self.pool_gate = nn.Linear(hidden, dim, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(4, dim))
        self.weights_proj = nn.Linear(hidden, heads, bias=False)

    @property
    def top_k(self) -> int:
        """The number of tokens each query selects, a multiple of four."""
        return self._top_k

    def forward(
        self, x: torch.Tensor, latent: torch.Tensor, layout: Microblocks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns index queries, pooled keys and signed head weights."""
        q = self.q_proj(latent).unflatten(-1, (-1, self.k_proj.out_features))
        members = layout.starts[:, None].long() + torch.arange(4, device=x.device)
        keys = self.k_norm(self.k_proj(x))[:, members]
        gates = self.pool_gate(x)[:, members].float() + self.position_bias.float()
        pooled = (keys * gates.softmax(2).to(keys.dtype)).sum(2)
        return q, pooled, self.weights_proj(x).float() * q.size(2) ** -0.5

    def reset_parameters(self) -> None:
        """Resets projections and starts the pooling gate with uniform position weights."""
        for mod in (self.q_proj, self.k_proj, self.k_norm, self.pool_gate, self.weights_proj):
            mod.reset_parameters()
        # Zero gates give each of the four tokens the same pooling weight.
        nn.init.zeros_(self.pool_gate.weight)
        nn.init.zeros_(self.position_bias)


def select_pools(
    projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor], layout: Microblocks, budget: int, packed: bool
) -> torch.Tensor:
    """Returns IDs of the highest scoring complete pools within each query's document."""
    q, k, weights = projections
    return select_compressed_blocks(
        q,
        k,
        weights.float() * q.size(-1) ** -0.5,
        budget // 4,
        4,
        bounds=(layout.lo, layout.hi) if packed else None,
    )


def pool_kl(
    projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pools: PoolSelection,
    teacher_q: torch.Tensor,
    teacher_k: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Distills the teacher's attention mass on complete pools, conditional on their selection.

    Returns:
        Mean KL over queries. A query with no completed pools contributes zero.
    """
    q, k, weights = projections
    batch, seq = q.shape[:2]
    layout, blocks = pools
    count = k.size(1) if blocks is None else blocks.size(-1)
    if not count or not seq or not batch:
        return sum((t.flatten()[:0].float().sum() for t in projections), q.new_zeros((), dtype=torch.float32))
    if (
        batch == 1
        and blocks is not None
        and count <= MAX_KL_KEYS
        and q.dtype == torch.bfloat16
        and supports_selected_dots(q)
        and supports_selected_dots(teacher_q)
        and torch.is_grad_enabled()
        and any(t.requires_grad for t in projections)
    ):
        recorder = SelectedIndexerKL(q, k, weights, blocks, scale=1.0)
        by_pool = supports_pooled_teacher(teacher_q, teacher_k, count)
        if by_pool:
            # Keep enough queries per pool for key reuse, and cap each fp32 teacher or student score buffer at 512 MiB.
            chunk = min(seq // 16, max(1, (1 << 27) // (count * max(q.size(2), teacher_q.size(2)))))
        else:
            chunk = max(1, (1 << 25) // (4 * count * teacher_q.size(2)))
        with torch.no_grad():
            for start in range(0, seq, chunk):
                rows = slice(start, start + chunk)
                ids, query = blocks[:, rows], teacher_q[:, rows]
                teacher = (
                    pooled_teacher_logits(query, teacher_k, ids, layout.starts, scale)
                    if by_pool
                    else _pool_teacher(layout, ids, start, query, teacher_k, scale, compile_reduction=seq >= 16384)
                )
                recorder.consume(teacher, start)
                del teacher
        return recorder.finish()
    positions = torch.arange(count, device=q.device, dtype=torch.int32)
    per_token = teacher_q.size(2) if supports_selected_dots(teacher_q) else teacher_k.size(2) * teacher_k.size(3)
    chunk = max(1, (1 << 22) // (batch * count * max(4 * per_token, q.size(2), q.size(-1))))

    def partial(query: torch.Tensor, keys: torch.Tensor, gates: torch.Tensor, start: int) -> torch.Tensor:
        end = start + query.size(1)
        if blocks is None:
            rows = positions.expand(batch, end - start, count)
            ids = rows.masked_fill((rows < layout.lo[start:end, None]) | (rows >= layout.hi[start:end, None]), -1)
        else:
            ids = blocks[:, start:end]
        with torch.no_grad():
            teacher = _pool_teacher(layout, ids, start, teacher_q[:, start:end], teacher_k, scale)
        dots = selected_dots(query, keys.unsqueeze(2), ids)
        scores = (dots.relu() * gates.unsqueeze(-1)).sum(2) * query.size(-1) ** -0.5
        return kl_sum(scores.masked_fill(ids < 0, -torch.inf), teacher.transpose(1, 2), None)

    loss = q.new_zeros((), dtype=torch.float32)
    keys = k.float()
    for start in range(0, seq, chunk):
        args = (q[:, start : start + chunk], keys, weights[:, start : start + chunk], start)
        loss = loss + (
            checkpoint(partial, *args, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled() and chunk < seq
            else partial(*args)
        )
    return loss / (batch * seq)


def _pool_logits(dots: torch.Tensor, ids: torch.Tensor, scale: float) -> torch.Tensor:
    # Each selected pool contains four complete tokens. All padding slots belong to absent pools.
    return (dots * scale).unflatten(-1, (-1, 4)).logsumexp(-1).masked_fill(ids[:, :, None] < 0, -torch.inf)


_compiled_pool_logits = torch.compile(_pool_logits, fullgraph=True)


def _pool_teacher(
    layout: Microblocks,
    ids: torch.Tensor,
    start: int,
    q: torch.Tensor,
    k: torch.Tensor,
    scale: float,
    *,
    compile_reduction: bool = False,
) -> torch.Tensor:
    tokens = layout.tokens(ids, start)[..., : 4 * ids.size(-1)]
    reduce = _compiled_pool_logits if compile_reduction else _pool_logits
    return reduce(selected_dots(q, k, tokens), ids, scale)
