from contextlib import nullcontext
from dataclasses import replace

import torch
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.dsa.attention import TeacherScores
from d9d_kernel.dsa.selected_kl import SelectedIndexerKL, supports_recording
from torch import nn

from d9d.nn.attention.grouped_query import GroupedQueryAttention
from d9d.nn.attention.multi_head_latent import MultiHeadLatentAttention
from d9d.nn.late_init import ModuleLateInit

from ..selected import detached_projections
from ..types import VarlenMetadata
from .lightning_indexer import LightningIndexer
from .loss import projected_indexer_kl_loss
from .selection import expand_attention_bias, select_keys


class DeepSeekSparseAttention(nn.Module, ModuleLateInit):
    """The routing and indexer training that DeepSeek sparse GQA and MLA share."""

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

    def _query_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the input of the indexer queries: the query bottleneck of MLA, as in DeepSeek-V3.2, or ``x``."""
        match self.attention:
            case MultiHeadLatentAttention():
                with detached_projections(x.device):
                    return self.attention.project_query_latent(x)
            case _:
                return x

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Computes attention over the top-k causal keys.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_mask: Optional boolean mask or additive bias. It must broadcast to
                ``(batch, num_heads, seq_len, seq_len)``.
            position_embeddings: Rotary cosine and sine embeddings.
            varlen: Segment boundaries of a packed row.
            indexer_warmup: Return the full-history indexer objective for dense warm-up.
            return_indexer_loss: Also compute the auxiliary KL on the keys selected for this attention call.

        Returns:
            Attention output, or a pair containing the attention output and scalar indexer loss.
        """
        batch, seq, _ = hidden_states.shape
        segments = None if varlen is None or varlen.max_seqlen == seq else varlen.segment_ids(seq)
        x = hidden_states.detach()
        index_rope = (position_embeddings[0].detach(), position_embeddings[1].detach())
        query_inputs = self._query_inputs(x)
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                q, k = self.attention.project_query_key_value(hidden_states, position_embeddings)[:2]
            warmup_bias = expand_attention_bias(
                None if attention_mask is None else attention_mask.detach(), batch, self._num_heads, seq
            )
            return projected_indexer_kl_loss(
                self.indexer(x, query_inputs, index_rope), q, k, self.attention.scaling, warmup_bias, None, segments
            )
        bias = expand_attention_bias(attention_mask, batch, self._num_heads, seq)
        history = seq if varlen is None else varlen.max_seqlen
        rank_keys = self.indexer.top_k < history
        projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if rank_keys or return_indexer_loss:
            with nullcontext() if return_indexer_loss else detached_projections(hidden_states.device):
                projections = self.indexer(x, query_inputs, index_rope)

        indices = None
        if rank_keys and projections is not None:
            index_q, index_k, index_weights = projections
            indices = select_keys(index_q, index_k, index_weights, self.indexer.top_k, bias, segments=segments)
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

        if (
            mask is None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.float32
            and not torch.is_autocast_enabled("cuda")
        ):
            mask = torch.ones((), dtype=torch.bool, device=hidden_states.device)
        if return_indexer_loss and projections is not None:
            observer = None
            if (
                isinstance(mask, IndexedKeys)
                and mask.bias is None
                and indices is not None
                and supports_recording(projections[0], indices)
                and torch.is_grad_enabled()
                and any(t.requires_grad for t in projections)
            ):
                recorder = SelectedIndexerKL(*projections, indices, self.attention.scaling)
                observer = TeacherScores(recorder, projections[0].size(2) * indices.size(-1))
                mask = replace(mask, consume_scores=observer)
                del recorder
            # The selected keys already lie in each query's document, so the attention takes no segments.
            output, q, k = self.attention(
                hidden_states, position_embeddings, None, attention_mask=mask, return_query_key=True
            )
            captured = observer.loss(q, k) if observer is not None else None
            loss = (
                captured
                if captured is not None
                else projected_indexer_kl_loss(
                    projections,
                    q.detach(),
                    k.detach(),
                    self.attention.scaling,
                    None if bias is None else bias.detach(),
                    indices,
                    segments,
                )
            )
            return output, loss
        del projections, indices
        return self.attention(hidden_states, position_embeddings, None, attention_mask=mask)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Distills the full causal attention distribution during dense indexer warm-up.

        Returns:
            Scalar KL divergence averaged over the batch and query positions.
        """
        return self(hidden_states, position_embeddings, varlen, attention_mask=attention_mask, indexer_warmup=True)

    def reset_parameters(self) -> None:
        """Resets the attention and indexer parameters."""
        self.attention.reset_parameters()
        self.indexer.reset_parameters()
