from typing import Any

import torch
from deep_ep import Buffer, EventOverlap
from torch.autograd.function import FunctionCtx

from d9d.kernel.moe.indices_to_multihot import fused_indices_to_multihot
from d9d.kernel.moe.permute_with_probs import moe_permute_with_probs, moe_unpermute_mask

from ..grouped_mm import ExpertTokenGroups
from .base import ExpertCommunicationHandler

_buffer: Buffer | None = None


def get_hidden_state_bytes(x: torch.Tensor) -> int:
    """Calculates the byte size of a hidden state tensor row.

    Args:
        x: Input tensor. Shape: ``(num_tokens, hidden_size)``.

    Returns:
        The size of a row in bytes.
    """
    return x.size(1) * max(x.element_size(), 2)


def init_deepep_buffer(group: torch.distributed.ProcessGroup, hidden_bytes: int):
    """Initializes or expands the global DeepEP communication buffer.

    Reuses the existing buffer if it has the same process group and enough space. Otherwise, allocates a new one.

    Args:
        group: Process group for the communication.
        hidden_bytes: Size of a single hidden state vector in bytes.
    """
    global _buffer  # ruff: ignore[global-statement] - one DeepEP buffer is shared by all MoE layers of the process
    num_nvl_bytes, num_rdma_bytes = 0, 0
    for config in (
        Buffer.get_dispatch_config(group.size()),
        Buffer.get_combine_config(group.size()),
    ):
        num_nvl_bytes = max(config.get_nvl_buffer_size_hint(hidden_bytes, group.size()), num_nvl_bytes)
        num_rdma_bytes = max(config.get_rdma_buffer_size_hint(hidden_bytes, group.size()), num_rdma_bytes)

    if (
        _buffer is None
        or _buffer.group != group
        or _buffer.num_nvl_bytes < num_nvl_bytes
        or _buffer.num_rdma_bytes < num_rdma_bytes
    ):
        _buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes)


class DeepEpDispatch(torch.autograd.Function):
    """Autograd function for the DeepEP dispatch operation."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, num_experts: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list, tuple, EventOverlap]:
        previous_event = Buffer.capture()
        (num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, previous_event) = (
            _buffer.get_dispatch_layout(
                topk_idx, num_experts, previous_event=previous_event, async_finish=True, allocate_on_comm_stream=True
            )
        )

        (recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event) = _buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=True,
            allocate_on_comm_stream=True,
        )

        event.current_stream_wait()

        num_recv_tokens_per_expert_list = torch.tensor(num_recv_tokens_per_expert_list)

        ctx.handle = handle

        return (recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle)

    @staticmethod
    def backward(
        ctx: FunctionCtx,
        grad_recv_x: torch.Tensor,
        grad_recv_topk_idx: torch.Tensor,
        grad_recv_topk_weights: torch.Tensor,
        grad_num_recv_tokens_per_expert_list: list,
        grad_handle: Any,
    ) -> tuple[torch.Tensor, None, torch.Tensor, None]:
        handle = ctx.handle

        # The communication stream must wait for the contiguous copy as well.
        grad_recv_x = grad_recv_x.contiguous()
        prev_event = Buffer.capture()

        (combined_grad_x, combined_grad_recv_topk_weights, event) = _buffer.combine(
            grad_recv_x,
            handle,
            topk_weights=grad_recv_topk_weights,
            async_finish=True,
            previous_event=prev_event,
            allocate_on_comm_stream=True,
        )

        event.current_stream_wait()

        return combined_grad_x, None, combined_grad_recv_topk_weights, None


class DeepEpCombine(torch.autograd.Function):
    """Autograd function for the DeepEP combine operation."""

    @staticmethod
    def forward(ctx: FunctionCtx, x: torch.Tensor, handle: Any) -> torch.Tensor:
        previous_event = Buffer.capture()

        combined_x, _, event = _buffer.combine(
            x, handle, async_finish=True, previous_event=previous_event, allocate_on_comm_stream=True
        )

        event.current_stream_wait()

        ctx.handle = handle

        return combined_x

    @staticmethod
    def backward(ctx: FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        handle = ctx.handle

        # A reduction can supply an expanded gradient. Capture only after the copy is queued.
        grad_output = grad_output.contiguous()
        previous_event = Buffer.capture()

        grad_x, _, _, _, _, event = _buffer.dispatch(
            grad_output,
            handle=handle,
            async_finish=True,
            previous_event=previous_event,
            allocate_on_comm_stream=True,
        )

        event.current_stream_wait()

        return grad_x, None


class DeepEpCommunicationHandler(ExpertCommunicationHandler):
    """MoE communication handler for expert-parallel ranks, based on the DeepEP library.

    Requires the ``d9d[backend-expert-parallel-deepep]`` extra.
    """

    def __init__(self, num_experts: int):
        """Constructs the ``DeepEpCommunicationHandler`` object.

        Args:
            num_experts: Total number of experts across all expert-parallel ranks.
        """
        self._num_experts = num_experts
        # Set in setup().
        self._num_experts_per_shard = None

        # Saved by dispatch() for combine().

        self._handle = None
        self._hidden_shape_before_permute = None
        self._unpermute_mapping = None

    def setup(self, group: torch.distributed.ProcessGroup, hidden_size: int, hidden_dtype: torch.dtype):
        """Initializes the DeepEP buffer and computes the number of experts per rank.

        Args:
            group: Process group that spans the expert-parallel ranks.
            hidden_size: Hidden size.
            hidden_dtype: Data type of the hidden states.

        Raises:
            ValueError: If ``num_experts`` is not divisible by the group size.
        """
        init_deepep_buffer(group, hidden_size * hidden_dtype.itemsize)

        if self._num_experts % group.size() != 0:
            raise ValueError(
                f"num_experts ({self._num_experts}) must be divisible by the process group size ({group.size()})."
            )

        self._num_experts_per_shard = self._num_experts // group.size()

    def dispatch(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, ExpertTokenGroups]:
        (hidden_states, topk_ids, topk_weights, tokens_per_expert, handle) = DeepEpDispatch.apply(
            hidden_states, topk_ids, topk_weights, self._num_experts
        )

        routing_map, routing_probs = fused_indices_to_multihot(topk_ids, topk_weights, self._num_experts_per_shard)

        self._hidden_shape_before_permute = hidden_states.shape

        hidden_states, routing_probs, reverse_permute_map = moe_permute_with_probs(
            hidden_states, routing_probs, routing_map, num_out_tokens=tokens_per_expert.sum().item()
        )

        self._handle = handle
        self._unpermute_mapping = reverse_permute_map

        # The tokens are permuted by the routing map, so it gives the counts of the experts on the device. DeepEP
        # reports the same counts on the host, so nothing is copied between the host and the device.
        return (
            hidden_states,
            routing_probs,
            ExpertTokenGroups(routing_map.sum(dim=0), host_counts=tokens_per_expert),
        )

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._handle is None:
            raise ValueError("Cannot run combine() before dispatch(). Call dispatch() first.")

        hidden_states = moe_unpermute_mask(
            hidden_states,
            self._unpermute_mapping,
            restore_shape=self._hidden_shape_before_permute,
        )

        hidden_states = DeepEpCombine.apply(hidden_states, self._handle)

        self._handle = None
        self._unpermute_mapping = None
        self._hidden_shape_before_permute = None

        return hidden_states
