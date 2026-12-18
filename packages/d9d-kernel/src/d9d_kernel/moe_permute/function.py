from typing import Any

import torch
import torch.nn.functional as F
from d9d_autograd.split_backward import GradDirection, needs_input_grad
from torch.autograd import Function

from .op import build_row_map, moe_permute_rows, moe_unpermute_rows


class MoEPermuteFunction(Function):
    """Autograd function that copies the tokens and their weights to the permuted rows."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, topk_weights: torch.Tensor, entry_of_row: torch.Tensor, row_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(row_map)
        permuted_x = moe_permute_rows(x, row_map, num_rows=entry_of_row.shape[0])
        permuted_weights = topk_weights.reshape(-1).index_select(0, entry_of_row)
        return permuted_x, permuted_weights

    @staticmethod
    def backward(  # ty: ignore[incompatible-method-override] - torch declares backward with variadic grad_outputs
        ctx: Any, grad_permuted_x: torch.Tensor, grad_permuted_weights: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        (row_map,) = ctx.saved_tensors
        grad_x = None
        if needs_input_grad(ctx, 0, GradDirection.inputs):
            grad_x = moe_unpermute_rows(grad_permuted_x, row_map)
        grad_weights = None
        if needs_input_grad(ctx, 1, GradDirection.inputs):
            num_rows = grad_permuted_weights.shape[0]
            # An entry without a row reads the zero appended at the end.
            flat_row_map = row_map.reshape(-1)
            index = torch.where(flat_row_map >= 0, flat_row_map, num_rows)
            grad_weights = F.pad(grad_permuted_weights, (0, 1)).index_select(0, index).view(row_map.shape)
        return grad_x, grad_weights, None, None


class MoEUnpermuteFunction(Function):
    """Autograd function that sums the permuted rows of each token."""

    @staticmethod
    def forward(ctx: Any, y: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(row_map)
        ctx.num_rows = y.shape[0]
        return moe_unpermute_rows(y, row_map)

    @staticmethod
    def backward(  # ty: ignore[incompatible-method-override] - torch declares backward with variadic grad_outputs
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, None]:
        if not needs_input_grad(ctx, 0, GradDirection.inputs):
            return None, None
        (row_map,) = ctx.saved_tensors
        return moe_permute_rows(grad_out, row_map, ctx.num_rows), None


def moe_permute(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int, num_out_rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copies each token once for each of its experts and groups the copies by expert.

    The rows of one expert are ordered by token, as a grouped GEMM expects. The function does not synchronize with
    the host.

    Args:
        x: Tokens. Shape: ``(num_tokens, hidden_size)``.
        topk_ids: Local experts of each token. An entry of ``-1`` gets no row, e.g. an expert on another rank.
            Shape: ``(num_tokens, top_k)``.
        topk_weights: Routing weight of each entry. Shape: ``(num_tokens, top_k)``.
        num_experts: Number of local experts.
        num_out_rows: Number of entries of ``topk_ids`` that are not ``-1``.

    Returns:
        A tuple of:

        *   The rows of the experts. Shape: ``(num_out_rows, hidden_size)``.
        *   The routing weight of each row. Shape: ``(num_out_rows,)``.
        *   The number of rows of each expert. Shape: ``(num_experts,)``.
        *   The row of each entry, or ``-1``. ``moe_unpermute()`` takes it. Shape: ``(num_tokens, top_k)``.

    Raises:
        ValueError: If the shapes of the inputs do not match, or ``num_out_rows`` is out of range.
    """
    if x.dim() != 2 or topk_ids.dim() != 2 or topk_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"x ({tuple(x.shape)}) must be (num_tokens, hidden_size) and topk_ids ({tuple(topk_ids.shape)}) "
            "must be (num_tokens, top_k)."
        )
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"topk_weights ({tuple(topk_weights.shape)}) must have the shape of topk_ids ({tuple(topk_ids.shape)})."
        )
    if not 0 <= num_out_rows <= topk_ids.numel():
        raise ValueError(f"num_out_rows ({num_out_rows}) must be between 0 and num_tokens * top_k.")

    entry_of_row, tokens_per_expert, row_map = build_row_map(topk_ids, num_experts, num_out_rows)
    permuted_x, permuted_weights = MoEPermuteFunction.apply(x, topk_weights, entry_of_row, row_map)
    return permuted_x, permuted_weights, tokens_per_expert, row_map


def moe_unpermute(y: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor:
    """Sums the rows of each token that ``moe_permute()`` made, in the original token order.

    The sum runs in fp32. It applies no weights.

    Args:
        y: Rows of the experts. Shape: ``(num_out_rows, hidden_size)``.
        row_map: The row of each entry, or ``-1``, as ``moe_permute()`` returns it. Shape: ``(num_tokens, top_k)``.

    Returns:
        The sum of the rows of each token, in the dtype of ``y``. Shape: ``(num_tokens, hidden_size)``.

    Raises:
        ValueError: If ``y`` or ``row_map`` is not two-dimensional.
    """
    if y.dim() != 2 or row_map.dim() != 2:
        raise ValueError(
            f"y ({tuple(y.shape)}) must be (num_out_rows, hidden_size) and row_map ({tuple(row_map.shape)}) "
            "must be (num_tokens, top_k)."
        )
    return MoEUnpermuteFunction.apply(y, row_map)
