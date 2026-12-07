from contextlib import nullcontext
from itertools import pairwise

import torch
from d9d_kernel.compressed import compressed_attention, compressed_indexer_kl, select_compressed_blocks
from torch import nn

from ..late_init import ModuleLateInit
from .dsa.selection import detached_projections
from .types import VarlenMetadata


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    width = cos.size(-1)
    if not width or not x.numel():
        return x
    prefix, pairs = x.split([x.size(-1) - width, width], -1)
    real, imag = pairs.unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((-imag, real), -1).flatten(-2)
    if x.ndim == 4:
        cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
    return torch.cat((prefix, pairs * cos.to(x.dtype) + rotated * sin.to(x.dtype)), -1)


class _Compressor(nn.Module):
    def __init__(self, hidden: int, dim: int, ratio: int, eps: float) -> None:
        super().__init__()
        self.ratio = ratio
        width = 2 * dim if ratio == 4 else dim
        self.values = nn.Linear(hidden, width, bias=False)
        self.gates = nn.Linear(hidden, width, bias=False)
        self.position_bias = nn.Parameter(torch.zeros(ratio, width))
        self.norm = nn.RMSNorm(dim, eps=eps)

    def _windows(self, x: torch.Tensor, pad: float) -> torch.Tensor:
        if self.ratio != 4:
            return x
        previous, current = x.chunk(2, -1)
        previous = torch.nn.functional.pad(previous[:, :-1], (0, 0, 0, 0, 1, 0), value=pad)
        return torch.cat((previous, current), 2)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        n = x.size(1) // self.ratio
        if n == 0:
            return x.new_empty((x.size(0), 0, self.norm.weight.numel()))
        closed = x[:, : n * self.ratio].float()
        with torch.autocast(x.device.type, enabled=False):
            val = torch.nn.functional.linear(closed, self.values.weight.float()).unflatten(1, (n, self.ratio))
            gate = (
                torch.nn.functional.linear(closed, self.gates.weight.float()).unflatten(1, (n, self.ratio))
                + self.position_bias.float()
            )
            pooled = (self._windows(val, 0) * self._windows(gate, -torch.inf).softmax(2)).sum(2)
        return _rotate(
            self.norm(pooled.to(x.dtype)),
            cos[:, : closed.size(1) : self.ratio],
            sin[:, : closed.size(1) : self.ratio],
        )

    def reset_parameters(self) -> None:
        self.values.reset_parameters()
        self.gates.reset_parameters()
        nn.init.zeros_(self.position_bias)
        self.norm.reset_parameters()


class _CompressedIndexer(nn.Module):
    def __init__(self, hidden: int, rank: int, heads: int, dim: int, top_k: int, eps: float) -> None:
        super().__init__()
        self.query = nn.Linear(rank, heads * dim, bias=False)
        self.gate = nn.Linear(hidden, heads, bias=False)
        self.keys = _Compressor(hidden, dim, 4, eps)
        self.dim = dim
        self.top_k = top_k

    def forward(
        self,
        x: torch.Tensor,
        latent: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        main_q: torch.Tensor,
        local: torch.Tensor,
        compressed: torch.Tensor,
        sink: torch.Tensor,
        window: int,
        with_loss: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qi = _rotate(self.query(latent.detach()).unflatten(-1, (-1, self.dim)), cos.detach(), sin.detach())
        ki = self.keys(x.detach(), cos.detach(), sin.detach()).to(qi.dtype)
        gates = self.gate(x.detach()) * (qi.size(2) * self.dim) ** -0.5
        ids = select_compressed_blocks(qi, ki, gates, self.top_k, self.keys.ratio)
        if not with_loss:
            return ids, qi.flatten()[:0].float().sum()
        return ids, compressed_indexer_kl(qi, ki, gates, ids, main_q, local, compressed, sink, window)

    def reset_parameters(self) -> None:
        self.query.reset_parameters()
        self.gate.reset_parameters()
        self.keys.reset_parameters()


class CompressedSparseAttention(nn.Module, ModuleLateInit):
    """DeepSeek-V4 shared-KV attention with CSA (ratio four) or HCA (ratio 128)."""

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
        window_size: int = 128,
        index_n_heads: int = 64,
        index_head_dim: int = 128,
        index_top_k: int = 512,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if (
            compress_ratio not in {4, 128}
            or min(
                hidden_size,
                num_heads,
                head_dim,
                query_rank,
                output_groups,
                output_rank,
                window_size,
                index_n_heads,
                index_head_dim,
                index_top_k,
            )
            < 1
            or num_heads % output_groups
        ):
            raise ValueError(
                "Expected CSA ratio 4 or HCA ratio 128, positive dimensions and evenly grouped output heads."
            )
        self.ratio = compress_ratio
        self.window = window_size
        self.head_dim = head_dim
        self.eps = norm_eps
        self.groups = output_groups
        self.query_down = nn.Linear(hidden_size, query_rank, bias=False)
        self.query_norm = nn.RMSNorm(query_rank, eps=norm_eps)
        self.query_up = nn.Linear(query_rank, num_heads * head_dim, bias=False)
        self.local_kv = nn.Linear(hidden_size, head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(head_dim, eps=norm_eps)
        self.compressor = _Compressor(hidden_size, head_dim, compress_ratio, norm_eps)
        self.indexer = (
            _CompressedIndexer(hidden_size, query_rank, index_n_heads, index_head_dim, index_top_k, norm_eps)
            if compress_ratio == 4
            else None
        )
        self.sink = nn.Parameter(torch.zeros(num_heads))
        self.output_down = nn.Parameter(torch.empty(output_groups, output_rank, num_heads * head_dim // output_groups))
        self.output_up = nn.Linear(output_groups * output_rank, hidden_size, bias=False)
        nn.init.uniform_(self.output_down, -(self.output_down.size(-1) ** -0.5), self.output_down.size(-1) ** -0.5)

    def _segment(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, with_loss: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.query_norm(self.query_down(x))
        q = self.query_up(latent).unflatten(-1, (-1, self.head_dim))
        q = _rotate(torch.nn.functional.rms_norm(q, (self.head_dim,), eps=self.eps), cos, sin)
        local = _rotate(self.kv_norm(self.local_kv(x)), cos, sin)
        compressed = self.compressor(x, cos, sin).to(local.dtype)
        ids = None
        loss = x.new_zeros((), dtype=torch.float32)
        if self.indexer is not None and (with_loss or compressed.size(1) > self.indexer.top_k):
            with nullcontext() if with_loss else detached_projections(x.device):
                selected, loss = self.indexer(
                    x, latent, cos, sin, q, local, compressed, self.sink, self.window, with_loss
                )
            if compressed.size(1) > self.indexer.top_k:
                ids = selected
        y = compressed_attention(q, local, compressed, ids, self.sink, self.window, self.ratio)
        groups = _rotate(y, cos, -sin).flatten(2).unflatten(-1, (self.groups, -1))
        return self.output_up(torch.einsum("bsgd,grd->bsgr", groups, self.output_down).flatten(2)), loss

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes compressed attention, optionally returning the mean CSA indexer KL.

        Returns:
            Projected values and, when requested, the auxiliary loss (zero for HCA).
        """
        cos, sin = position_embeddings
        b, n = hidden_states.shape[:2]
        cuts = [0, n] if varlen is None else varlen.cu_seqlens.tolist()
        parts = []
        total = hidden_states.new_zeros((), dtype=torch.float32)
        for start, end in pairwise(cuts):
            if end > start:
                y, kl = self._segment(
                    hidden_states[:, start:end], cos[:, start:end], sin[:, start:end], return_indexer_loss
                )
                parts.append(y)
                total = total + kl
        if parts:
            out = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        else:
            out = hidden_states[:, :0]
        return (out, total / max(b * n, 1)) if return_indexer_loss else out

    def reset_parameters(self) -> None:
        """Initializes projections, compressors, RMSNorm scales and head sinks."""
        for layer in (
            self.query_down,
            self.query_norm,
            self.query_up,
            self.local_kv,
            self.kv_norm,
            self.compressor,
            self.output_up,
        ):
            layer.reset_parameters()
        if self.indexer is not None:
            self.indexer.reset_parameters()
        nn.init.zeros_(self.sink)
        nn.init.uniform_(self.output_down, -(self.output_down.size(-1) ** -0.5), self.output_down.size(-1) ** -0.5)
