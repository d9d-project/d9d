from typing import Any

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from d9d.autograd.split_backward import GradDirection, needs_input_grad

from .op import linear_cross_entropy_backward, linear_cross_entropy_forward


class LinearCrossEntropyFunction(Function):
    """Autograd function for the cross-entropy of a linear projection."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        grad_threshold: float,
        max_buffer_bytes: int,
    ) -> torch.Tensor:
        loss, lse, tile_mass = linear_cross_entropy_forward(
            hidden_states, weight, targets, ignore_index, grad_threshold
        )
        ctx.save_for_backward(hidden_states, weight, targets, loss, lse, tile_mass)
        ctx.ignore_index = ignore_index
        ctx.grad_threshold = grad_threshold
        ctx.max_buffer_bytes = max_buffer_bytes
        return loss

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_loss: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None]:
        hidden_states, weight, targets, loss, lse, tile_mass = ctx.saved_tensors
        grad_hidden, grad_weight = linear_cross_entropy_backward(
            grad_loss,
            hidden_states,
            weight,
            targets,
            ignore_index=ctx.ignore_index,
            loss=loss,
            lse=lse,
            tile_mass=tile_mass,
            grad_threshold=ctx.grad_threshold,
            max_buffer_bytes=ctx.max_buffer_bytes,
            compute_grad_hidden=needs_input_grad(ctx, 0, GradDirection.inputs),
            compute_grad_weight=needs_input_grad(ctx, 1, GradDirection.weight),
        )
        return grad_hidden, grad_weight, None, None, None, None


def linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    grad_threshold: float = 0.0,
    max_buffer_bytes: int = 256 << 20,
) -> torch.Tensor:
    """Computes the per-token cross-entropy of ``hidden_states @ weight.T`` without materializing the logits.

    The forward pass accumulates the logits in fp32 and never writes them to memory. The backward pass recomputes
    them in chunks of the vocabulary. Both passes are deterministic.

    The backward pass can skip the tiles of logits that carry little softmax mass. With a large vocabulary and a
    trained model, most tiles are such tiles, so skipping them makes the backward pass faster. The gradients of the
    skipped logits become zero.

    Args:
        hidden_states: Hidden states. Shape: ``(..., hidden_size)``.
        weight: Output projection with the dtype of ``hidden_states``. Shape: ``(vocab_size, hidden_size)``.
        targets: Target vocabulary indices in ``[0, vocab_size)`` or ``ignore_index``. Shape: ``(...)``.
        ignore_index: Target value of the tokens that get zero loss and no gradient.
        grad_threshold: Budget of the gradient that the backward pass may drop. For each token, the pass skips the
            tiles of 32 x 32 logits with the smallest softmax mass, as long as the L1 norm of the skipped softmax
            gradient of the token stays below ``grad_threshold`` times the largest gradient mass of a token,
            ``max(grad_loss.abs() * (1 - p_target))``. It keeps the tiles of the targets. A flat softmax, as in a
            freshly initialized model, spreads the mass over all tiles, so the pass skips few of them. With ``0``,
            the gradients are exact. The pass then uses tiles of 128 x 128 logits and skips only the tiles of tokens
            with a zero gradient, such as ignored tokens.
        max_buffer_bytes: Upper bound of the memory for the logit gradients of one vocabulary chunk in the
            backward pass. A chunk holds at least one tile.

    Returns:
        The loss of each token in fp32. Shape: ``(...)``.

    Raises:
        ValueError: If the shapes or dtypes of the arguments do not match, or if ``grad_threshold`` is outside
            ``[0, 1)``.
    """
    hidden_size = hidden_states.shape[-1]
    if weight.ndim != 2 or weight.shape[1] != hidden_size:
        raise ValueError(f"Expected weight of shape (vocab_size, {hidden_size}), got weight ({tuple(weight.shape)}).")
    if hidden_states.shape[:-1] != targets.shape:
        raise ValueError(
            f"Expected targets of shape {tuple(hidden_states.shape[:-1])}, got targets ({tuple(targets.shape)})."
        )
    if hidden_states.dtype != weight.dtype:
        raise ValueError(f"hidden_states ({hidden_states.dtype}) and weight ({weight.dtype}) must have the same dtype.")
    if not 0 <= grad_threshold < 1:
        raise ValueError(f"grad_threshold ({grad_threshold}) must be in [0, 1).")

    loss = LinearCrossEntropyFunction.apply(
        hidden_states.reshape(-1, hidden_size).contiguous(),
        weight.contiguous(),
        targets.reshape(-1).contiguous(),
        ignore_index,
        grad_threshold,
        max_buffer_bytes,
    )
    return loss.view(targets.shape)
