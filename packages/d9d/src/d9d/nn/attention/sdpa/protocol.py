from typing import Protocol

import torch

from .types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries


class SdpaBackend(Protocol):
    """Protocol for scaled dot-product attention (SDPA) backends.

    A backend computes attention over one key block without autograd. ``sdpa()`` merges the blocks and adds
    autograd.
    """

    def forward(self, queries: SdpaQueries, keys: SdpaKeyBlock) -> SdpaOutput:
        """Computes attention over one key block, with the output in the dtype of the values.

        A query that sees no key gets a zero output and a log-sum-exp of ``-inf``.

        Args:
            queries: The queries.
            keys: The key block.

        Returns:
            The output and the log-sum-exp of this block.

        Raises:
            ValueError: If the kernel cannot run the window at this ``end_distance``.
        """
        ...

    def backward(
        self,
        queries: SdpaQueries,
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients:
        """Computes the gradients that flow through one key block.

        Args:
            queries: The queries.
            keys: The key block.
            merged: The merged result of all key blocks of these queries and the sink.
            grad_out: The gradient of ``merged.out``.
            grad_lse: The gradient of ``merged.lse``, or ``None`` if nothing reads it.

        Returns:
            The gradients of the queries, keys, values and extra inputs. The gradient of ``common_inputs`` covers
            only this call, so the caller sums it over the calls.

        Raises:
            ValueError: If the kernel cannot run the window at this ``end_distance``, or cannot take ``grad_lse``.
        """
        ...
