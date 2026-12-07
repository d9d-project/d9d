from contextlib import nullcontext
from dataclasses import replace
from typing import Literal, NamedTuple, overload

import torch
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.dsa.attention import TeacherScores
from d9d_kernel.dsa.selected_kl import SelectedIndexerKL, supports_recording
from torch import nn

from d9d.nn.attention.grouped_query import GroupedQueryAttention
from d9d.nn.attention.multi_head_latent import MultiHeadLatentAttention
from d9d.nn.late_init import ModuleLateInit

from ..selected import Microblocks, detached_projections
from ..types import VarlenMetadata
from .kpool import KPoolIndexer, PoolSelection, pool_kl, select_pools
from .lightning_indexer import LightningIndexer
from .loss import projected_indexer_kl_loss
from .selection import expand_attention_bias, select_keys

_AttentionResult = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


class IndexSelection(NamedTuple):
    """The indices and optional differentiable indexer projections from the producer of a shared route.

    Attributes:
        indices: Key indices that each query attends to, padded with ``-1``. If ``None``, each query attends to all
            causal keys of its document. Shape: ``(batch, seq_len, num_selected)``.
        projections: Indexer queries, keys and head weights for the indexer loss. ``None`` if the producer did not
            retain them.
        warmup: Whether the producer ran in the dense indexer warm-up mode.
        pools: Pools of a KPool indexer. ``None`` for a lightning indexer.
    """

    indices: torch.Tensor | None
    projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    warmup: bool
    pools: PoolSelection | None = None

    def loss(
        self, q: torch.Tensor, k: torch.Tensor, scale: float, bias: torch.Tensor | None, segments: torch.Tensor | None
    ) -> torch.Tensor:
        """Distills this layer's detached teacher into the producer's indexer.

        Returns:
            The scalar KL averaged across queries.

        Raises:
            ValueError: If the producer did not retain indexer projections.
        """
        if self.projections is None:
            raise ValueError("Request indexer loss from the producer when sharing its projections for training.")
        if self.pools is not None:
            return pool_kl(self.projections, self.pools, q.detach(), k.detach(), scale)
        return projected_indexer_kl_loss(
            self.projections,
            q.detach(),
            k.detach(),
            scale,
            bias.detach() if bias is not None else None,
            self.indices,
            segments,
        )


class DeepSeekSparseAttention(nn.Module, ModuleLateInit):
    """The routing and indexer training that DeepSeek sparse GQA and MLA share."""

    attention: GroupedQueryAttention | MultiHeadLatentAttention
    indexer: LightningIndexer | KPoolIndexer | None
    _num_heads: int
    _use_kernel: bool

    def _attention_mask(
        self, indices: torch.Tensor, bias: torch.Tensor | None, dtype: torch.dtype, block_size: int = 1
    ) -> IndexedKeys | torch.Tensor:
        selected = IndexedKeys(indices, bias, block_size=block_size)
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

    def _select(
        self,
        indexer: LightningIndexer | KPoolIndexer,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None,
        bias: torch.Tensor | None,
        segments: torch.Tensor | None,
        return_indexer_loss: bool,
        indexer_warmup: bool,
    ) -> IndexSelection:
        seq = hidden_states.size(1)
        x = hidden_states.detach()
        query_inputs = self._query_inputs(x)
        match indexer:
            case KPoolIndexer():
                if bias is not None:
                    raise ValueError(
                        "KPool takes document boundaries through varlen and does not support pairwise biases."
                    )
                layout = Microblocks.build(seq, hidden_states.device, varlen)
                with nullcontext() if return_indexer_loss else detached_projections(x.device):
                    projections = indexer(x, query_inputs, layout)
                blocks = (
                    None if indexer_warmup else select_pools(projections, layout, indexer.top_k, segments is not None)
                )
                ids = None if blocks is None else layout.tokens(blocks, 0)
                return IndexSelection(
                    ids, projections if return_indexer_loss else None, indexer_warmup, PoolSelection(layout, blocks)
                )
            case LightningIndexer():
                history = seq if varlen is None else varlen.max_seqlen
                rank_keys = indexer.top_k < history
                token_projections: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
                if rank_keys or return_indexer_loss:
                    cos, sin = position_embeddings
                    with nullcontext() if return_indexer_loss else detached_projections(hidden_states.device):
                        token_projections = indexer(x, query_inputs, (cos.detach(), sin.detach()))

                indices = None
                if rank_keys and token_projections is not None and not indexer_warmup:
                    index_q, index_k, index_weights = token_projections
                    indices = select_keys(index_q, index_k, index_weights, indexer.top_k, bias, segments=segments)
                elif not indexer_warmup and segments is not None and varlen is not None:
                    # Every key fits. Enumerate only the query's segment, without scoring the pack.
                    positions = torch.arange(seq, device=hidden_states.device, dtype=torch.int32)
                    offsets = torch.arange(history, device=positions.device, dtype=positions.dtype)
                    keys = positions[:, None] - offsets
                    indices = keys.masked_fill_(keys < varlen.cu_seqlens[segments, None], -1).unsqueeze(0)

                return IndexSelection(indices, token_projections if return_indexer_loss else None, indexer_warmup)
            case _:
                raise TypeError(f"indexer ({type(indexer).__name__}) must be a LightningIndexer or a KPoolIndexer.")

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
        routing: IndexSelection | None = None,
        return_routing: Literal[False] = False,
    ) -> _AttentionResult: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
        routing: IndexSelection | None = None,
        return_routing: Literal[True],
    ) -> tuple[_AttentionResult, IndexSelection]: ...

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        return_indexer_loss: bool = False,
        indexer_warmup: bool = False,
        routing: IndexSelection | None = None,
        return_routing: bool = False,
    ) -> _AttentionResult | tuple[_AttentionResult, IndexSelection]:
        """Computes attention over the top-k causal keys.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_mask: Optional boolean mask or additive bias. It must broadcast to
                ``(batch, num_heads, seq_len, seq_len)``.
            position_embeddings: Rotary cosine and sine embeddings.
            varlen: Segment boundaries of a packed row.
            routing: Producer selection for the same batch, causal mask and packed boundaries.
            return_routing: Pair the usual result with the selection for subsequent layers.
            indexer_warmup: Return the full-history indexer objective for dense warm-up.
            return_indexer_loss: Also compute the auxiliary KL on the keys selected for this attention call.

        Returns:
            The attention output and any requested KL, paired with the selection if requested.

        Raises:
            ValueError: If the producer and consumer routing modes differ or a KPool layer receives a pairwise bias.
        """
        batch, seq, _ = hidden_states.shape
        segments = None if varlen is None or varlen.max_seqlen == seq else varlen.segment_ids(seq)
        if indexer_warmup and attention_mask is not None:
            attention_mask = attention_mask.detach()
        bias = expand_attention_bias(attention_mask, batch, self._num_heads, seq)
        if routing is None:
            if self.indexer is None:
                raise ValueError(
                    "A shared layer requires routing from a producer. Pass the routing of the producer layer."
                )
            routing = self._select(
                self.indexer,
                hidden_states,
                position_embeddings,
                varlen,
                bias,
                segments,
                return_indexer_loss or indexer_warmup,
                indexer_warmup,
            )
        elif self.indexer is not None:
            raise ValueError("Only a shared layer accepts an external selection.")
        if routing.pools is not None and bias is not None:
            raise ValueError("KPool takes document boundaries through varlen and does not support pairwise biases.")
        if routing.warmup != indexer_warmup:
            raise ValueError("Producer and consumer must use the same warm-up mode.")
        if indexer_warmup:
            with detached_projections(hidden_states.device):
                q, k = self.attention.project_query_key_value(hidden_states, position_embeddings)[:2]
            result = routing.loss(q, k, self.attention.scaling, bias, segments)
        else:
            result = self._attend(hidden_states, position_embeddings, routing, bias, segments, return_indexer_loss)
        return (result, routing) if return_routing else result

    def _attend(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        routing: IndexSelection,
        bias: torch.Tensor | None,
        segments: torch.Tensor | None,
        return_indexer_loss: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        indices, projections = routing.indices, routing.projections
        seq = hidden_states.size(1)
        mask: IndexedKeys | torch.Tensor | None = None
        if indices is not None:
            device_type = hidden_states.device.type
            dtype = (
                torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else hidden_states.dtype
            )
            mask = self._attention_mask(indices, bias, dtype, 4 if routing.pools is not None else 1)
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
        if return_indexer_loss:
            observer = None
            if (
                projections is not None
                and routing.pools is None
                and isinstance(mask, IndexedKeys)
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
            loss = captured if captured is not None else routing.loss(q, k, self.attention.scaling, bias, segments)
            return output, loss
        return self.attention(hidden_states, position_embeddings, None, attention_mask=mask)

    def indexer_loss(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        varlen: VarlenMetadata | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        routing: IndexSelection | None = None,
    ) -> torch.Tensor:
        """Distills the full causal attention distribution during dense indexer warm-up.

        Returns:
            Scalar KL divergence averaged over the batch and query positions.
        """
        return self(
            hidden_states,
            position_embeddings,
            varlen,
            attention_mask=attention_mask,
            indexer_warmup=True,
            routing=routing,
        )

    def reset_parameters(self) -> None:
        """Resets the attention and indexer parameters."""
        self.attention.reset_parameters()
        if self.indexer is not None:
            self.indexer.reset_parameters()
