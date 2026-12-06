from contextlib import nullcontext
from typing import Literal, overload

import torch
from d9d_kernels.dsa import IndexedKeys
from torch import nn

from d9d.nn.attention.grouped_query import GroupedQueryAttention
from d9d.nn.attention.multi_head_latent import MultiHeadLatentAttention
from d9d.nn.late_init import ModuleLateInit

from ..types import VarlenMetadata
from .lightning_indexer import LightningIndexer
from .loss import indexer_kl_loss, projected_indexer_kl_loss
from .selection import detached_projections, expand_attention_bias, select_keys


class _SparseAttention(nn.Module, ModuleLateInit):
    """Routing and indexer training shared by GQA and MLA."""

    attention: GroupedQueryAttention | MultiHeadLatentAttention
    indexer: LightningIndexer
    _num_heads: int
    _use_kernel: bool

    def _attention_mask(
        self, indices: torch.Tensor, bias: torch.Tensor | None, dtype: torch.dtype
    ) -> IndexedKeys | torch.Tensor:
        selected = IndexedKeys(indices, bias)
        use_kernel = (
            self._use_kernel
            and indices.is_cuda
            and torch.version.hip is None
            and dtype in {torch.bfloat16, torch.float16}
            and torch.cuda.get_device_capability(indices.device)[0] >= 8
            and not torch.are_deterministic_algorithms_enabled()
            and (bias is None or not bias.requires_grad)
        )
        return selected if use_kernel else selected.dense_mask(dtype)

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: Literal[False] = False,
        indexer_warmup: bool = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes attention over the top-k causal keys.

        Args:
            hidden_states: Input of shape ``(batch, seq, hidden_size)``.
            attention_mask: Optional boolean mask or additive bias broadcastable to ``(batch, heads, seq, seq)``.
            position_embeddings: Rotary cosine and sine embeddings.
            varlen: Segment boundaries of a packed row.
            indexer_warmup: Return the full-history indexer objective for dense warm-up.
            return_indexer_loss: Also compute the auxiliary KL on the keys selected for this attention call.

        Returns:
            Attention output, or a pair containing the attention output and scalar indexer loss.
        """
        batch, seq, _ = hidden_states.shape
        segments = None if varlen is None or varlen.max_seqlen == seq else varlen.segment_ids(seq)
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                q, k = self.attention.project_query_key_value(hidden_states, position_embeddings)[:2]
            return indexer_kl_loss(
                self.indexer,
                hidden_states.detach(),
                q,
                k,
                self.attention.scaling,
                attention_mask,
                position_embeddings,
                segments=segments,
            )
        bias = expand_attention_bias(attention_mask, batch, self._num_heads, seq)
        history = seq if varlen is None else varlen.max_seqlen
        rank_keys = self.indexer.top_k < history
        projections = None
        if rank_keys or return_indexer_loss:
            cos, sin = position_embeddings
            with nullcontext() if return_indexer_loss else detached_projections(hidden_states.device):
                projections = self.indexer.project(hidden_states.detach(), (cos.detach(), sin.detach()))

        indices = None
        if rank_keys and projections is not None:
            indices = select_keys(*projections, self.indexer.top_k, bias, segments=segments)
        elif segments is not None and varlen is not None:
            # Every key fits. Enumerate only the query's segment, without scoring the pack.
            positions = torch.arange(seq, device=hidden_states.device, dtype=torch.int32)
            offsets = torch.arange(history, device=positions.device, dtype=positions.dtype)
            keys = positions[:, None] - offsets
            indices = keys.masked_fill_(keys < varlen.cu_seqlens[segments, None], -1).unsqueeze(0)

        mask: IndexedKeys | torch.Tensor | None = None
        if indices is not None:
            device_type = hidden_states.device.type
            dtype = (
                torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else hidden_states.dtype
            )
            mask = self._attention_mask(indices, bias, dtype)
        elif bias is not None:
            positions = torch.arange(seq, device=hidden_states.device)
            mask = bias.masked_fill(positions > positions[:, None], -torch.inf)

        if return_indexer_loss and projections is not None:
            output, q, k = self.attention(
                hidden_states, mask, position_embeddings, is_causal=mask is None, return_query_key=True
            )
            loss = projected_indexer_kl_loss(
                projections,
                q.detach(),
                k.detach(),
                self.attention.scaling,
                None if bias is None else bias.detach(),
                indices,
                segments,
            )
            return output, loss
        del projections, indices
        return self.attention(hidden_states, mask, position_embeddings, is_causal=mask is None)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Distils the full causal attention distribution during dense indexer warm-up.

        Returns:
            Scalar KL divergence averaged over the batch and query positions.
        """
        return self(hidden_states, attention_mask, position_embeddings, varlen, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets the attention and indexer parameters."""
        self.attention.reset_parameters()
        self.indexer.reset_parameters()
