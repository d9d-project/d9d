from typing import Any

import torch
from d9d_autograd.split_backward import GradDirection, needs_input_grad
from torch.autograd import Function
from torch.autograd.function import once_differentiable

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
        temperature: float,
        grad_threshold: float,
        skip_tiles: bool,
        max_buffer_bytes: int,
    ) -> torch.Tensor:
        loss, lse, tile_mass = linear_cross_entropy_forward(
            hidden_states, weight, targets, ignore_index, temperature, skip_tiles
        )
        # Only the skipping needs the loss. Saving it otherwise would forbid in-place changes of the returned loss.
        ctx.save_for_backward(hidden_states, weight, targets, loss if skip_tiles else None, lse, tile_mass)
        ctx.ignore_index = ignore_index
        ctx.temperature = temperature
        ctx.grad_threshold = grad_threshold
        ctx.max_buffer_bytes = max_buffer_bytes
        return loss

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad_loss: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None, None]:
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
            temperature=ctx.temperature,
            grad_threshold=ctx.grad_threshold,
            max_buffer_bytes=ctx.max_buffer_bytes,
            compute_grad_hidden=needs_input_grad(ctx, 0, GradDirection.inputs),
            compute_grad_weight=needs_input_grad(ctx, 1, GradDirection.weight),
        )
        return grad_hidden, grad_weight, None, None, None, None, None, None


def linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    grad_threshold: float = 0.0,
    max_buffer_bytes: int = 256 << 20,
) -> torch.Tensor:
    """Computes the per-token cross-entropy of a linear projection without materializing the logits.

    The logits are ``hidden_states @ weight.T / temperature``, and the loss of a token is
    ``-log_softmax(logits)[target]``. Both passes are deterministic.

    Args:
        hidden_states: Hidden states. Shape: ``(..., hidden_size)``.
        weight: Output projection with the dtype of ``hidden_states``. Shape: ``(vocab_size, hidden_size)``.
        targets: Target vocabulary indices in ``[0, vocab_size)`` or ``ignore_index``. Shape: ``(...)``.
        ignore_index: Target value of the tokens that get zero loss and no gradient.
        temperature: The value that divides the logits, e.g. the sampling temperature in reinforcement learning.
        grad_threshold: Gradient that the backward pass may drop to skip work. The gradient mass of a token is
            ``grad_loss.abs() * (1 - p_target)``. For each token, the L1 norm of the dropped softmax gradient stays
            below ``grad_threshold`` times the largest gradient mass of the call. The bound is the same for all
            tokens. So a token with a small gradient, e.g. a confident one, can lose a large share of it. The
            gradients also depend on which tokens share the call. The logits of the targets are never skipped. With
            ``0``, the gradients are exact.
        max_buffer_bytes: Upper bound of the buffer for the logit gradients of one vocabulary chunk in the
            backward pass. A chunk holds at least one tile.

    Returns:
        The loss of each token in fp32. With a positive ``grad_threshold``, the backward pass reads it, so it must
        not change in place. Shape: ``(...)``.

    Raises:
        ValueError: If the shapes or dtypes of the arguments do not match, if ``temperature`` is not positive, or if
            ``grad_threshold`` is outside ``[0, 1)``.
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
    if temperature <= 0:
        raise ValueError(f"temperature ({temperature}) must be positive.")
    if not 0 <= grad_threshold < 1:
        raise ValueError(f"grad_threshold ({grad_threshold}) must be in [0, 1).")

    loss = LinearCrossEntropyFunction.apply(
        hidden_states.reshape(-1, hidden_size).contiguous(),
        weight.contiguous(),
        targets.reshape(-1).contiguous(),
        ignore_index,
        temperature,
        grad_threshold,
        # Only the backward pass reads the tile masses.
        grad_threshold > 0 and torch.is_grad_enabled() and (hidden_states.requires_grad or weight.requires_grad),
        max_buffer_bytes,
    )
    return loss.view(targets.shape)
