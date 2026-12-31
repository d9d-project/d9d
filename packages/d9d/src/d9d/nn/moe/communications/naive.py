import torch
from d9d_kernel.moe_permute import moe_permute, moe_unpermute

from ..grouped_mm import ExpertTokenGroups
from .base import ExpertCommunicationHandler


class NoCommunicationHandler(ExpertCommunicationHandler):
    """MoE communication handler for the case when all experts are on the local device.

    This handler does no communication. It only sorts the tokens by expert index.
    """

    def __init__(self, num_experts: int):
        """Constructs the ``NoCommunicationHandler`` object.

        Args:
            num_experts: Number of local experts.
        """
        self._num_experts = num_experts

        self._row_map: torch.Tensor | None = None

    def dispatch(
        self, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, ExpertTokenGroups]:
        # Every token goes to exactly top-k experts, so the permuted row count is known without the counts.
        hidden_states, routing_weights, tokens_per_expert, self._row_map = moe_permute(
            hidden_states, topk_ids, topk_weights, num_experts=self._num_experts, num_out_rows=topk_ids.numel()
        )
        return hidden_states, routing_weights, ExpertTokenGroups(tokens_per_expert)

    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._row_map is None:
            raise ValueError("Cannot run combine() before dispatch(). Call dispatch() first.")

        hidden_states = moe_unpermute(hidden_states, self._row_map)
        self._row_map = None
        return hidden_states
