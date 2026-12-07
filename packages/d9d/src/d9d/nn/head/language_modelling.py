from collections.abc import Mapping, Sequence
from typing import cast

import torch
from d9d_kernel.linear_cross_entropy import linear_cross_entropy
from torch import nn

from .base import TaskHead
from .io import SequenceCausalLMHeadShared, SequenceCausalLMOutput

LM_IGNORE_INDEX = -100
"""Label index that the LM head ignores when computing the loss."""

LM_GRAD_THRESHOLD = 2**-5
"""The default ``grad_threshold`` of the LM head: faster than exact gradients, at a small cost to single tokens."""


class SplitLanguageModellingHead(TaskHead[SequenceCausalLMHeadShared, SequenceCausalLMOutput]):
    """Language modeling head with a split vocabulary that computes per-token cross-entropy loss.

    Each vocabulary split (e.g. regular and special tokens) has its own linear layer. The forward pass
    concatenates their weights in ``split_order``. It computes the loss with
    ``d9d_kernel.linear_cross_entropy.linear_cross_entropy()``, which does not materialize the logits.
    """

    def __init__(
        self,
        split_vocab_size: Mapping[str, int],
        split_order: Sequence[str],
        hidden_size: int,
        grad_threshold: float = LM_GRAD_THRESHOLD,
    ):
        """Constructs the ``SplitLanguageModellingHead`` object.

        Args:
            split_vocab_size: Mapping from split names to their vocabulary sizes.
            split_order: Order in which vocabulary splits are concatenated. This defines which global
                indices belong to each split.
            hidden_size: Hidden size.
            grad_threshold: Gradient that the backward pass may drop to skip work. For each token, it bounds the
                dropped softmax gradient by a share of the largest gradient mass of the call. See
                ``d9d_kernel.linear_cross_entropy.linear_cross_entropy()``. With ``0``, the gradients are exact.

        Raises:
            ValueError: If ``grad_threshold`` is outside ``[0, 1)``.
        """
        super().__init__()

        if not 0 <= grad_threshold < 1:
            raise ValueError(f"grad_threshold ({grad_threshold}) must be in [0, 1).")

        lm_head = nn.ModuleDict(
            {
                split_name: nn.Linear(hidden_size, vocab_size, bias=False)
                for split_name, vocab_size in split_vocab_size.items()
            }
        )

        self.lm_head: Mapping[str, nn.Linear] = cast(Mapping[str, nn.Linear], lm_head)
        self._split_order = split_order
        self._hidden_size = hidden_size
        self._grad_threshold = grad_threshold

    def forward(self, hidden_states: torch.Tensor, shared: SequenceCausalLMHeadShared) -> SequenceCausalLMOutput:
        """Computes the cross-entropy loss for the given hidden states and labels.

        Args:
            hidden_states: Hidden states. Shape: ``(batch, seq_len, hidden_size)``.
            shared: The head shared input. Its ``labels`` index the global vocabulary formed by
                concatenating the splits in ``split_order``. Labels equal to ``LM_IGNORE_INDEX`` are ignored.

        Returns:
            The causal LM output holding the unreduced per-token loss, with the shape of ``labels``.
        """
        lm_head_weight = torch.cat([self.lm_head[split_name].weight for split_name in self._split_order], dim=0)

        losses = linear_cross_entropy(
            hidden_states,
            lm_head_weight,
            shared.labels,
            ignore_index=LM_IGNORE_INDEX,
            temperature=shared.temperature,
            grad_threshold=self._grad_threshold,
        )
        return SequenceCausalLMOutput(cross_entropy=losses)

    def reset_parameters(self):
        """Resets module parameters."""
        for head in self.lm_head.values():
            head.reset_parameters()
