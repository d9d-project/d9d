from collections.abc import Mapping
from typing import Any

import d9d_pytree as pytree
import torch


class StageInputs:
    """The inputs of a forward pass of a stage, and the leaves that the graphs of its regions read instead of them."""

    def __init__(self, inputs: Any):
        """Constructs the ``StageInputs`` object.

        Args:
            inputs: The inputs of the stage as a PyTree.
        """
        self._flat, self._spec = pytree.tree_flatten(inputs)
        # The regions read leaves of their own, so that their backward passes neither stop at nor run through the
        # graph that produced the inputs.
        self._leaves = {
            value: value.detach().requires_grad_()
            for value in self._flat
            if isinstance(value, torch.Tensor) and value.requires_grad
        }
        self._tree = pytree.tree_unflatten(
            self._spec, [value if (leaf := self._leaf_of(value)) is None else leaf for value in self._flat]
        )

    def _leaf_of(self, value: Any) -> torch.Tensor | None:
        return self._leaves.get(value) if isinstance(value, torch.Tensor) else None

    @property
    def tree(self) -> Any:
        """The inputs with a leaf in place of each differentiable tensor, which the stage computes with."""
        return self._tree

    @property
    def leaves(self) -> list[torch.Tensor]:
        """The leaves of the differentiable inputs."""
        return list(self._leaves.values())

    def grads(self, grads: Mapping[torch.Tensor, torch.Tensor]) -> list[torch.Tensor | None]:
        """Returns the gradient of each leaf of the inputs.

        Args:
            grads: The gradients of the leaves that a backward pass computed.

        Returns:
            The gradients in the order of the flattened inputs, ``None`` for an input without a gradient.
        """
        return [None if (leaf := self._leaf_of(value)) is None else grads.get(leaf) for value in self._flat]

    def grads_tree(self, input_grads: list[torch.Tensor | None]) -> Any:
        """Returns the gradients of the inputs in the structure of the inputs.

        Args:
            input_grads: The gradients that ``grads()`` returned.

        Returns:
            The gradients as a PyTree shaped like the inputs.
        """
        return pytree.tree_unflatten(self._spec, input_grads)

    def backward(self, input_grads: list[torch.Tensor | None]):
        """Passes the gradients of the inputs on to the inputs themselves, as an ordinary backward pass does.

        A leaf input accumulates its gradient, and an input that another graph computed continues its backward pass.

        Args:
            input_grads: The gradients that ``grads()`` returned.
        """
        seeded: dict[torch.Tensor, torch.Tensor] = {}
        for value, grad in zip(self._flat, input_grads, strict=True):
            # A tensor that the inputs hold several times gets its gradient once.
            if grad is not None and value not in seeded:
                seeded[value] = grad
        if seeded:
            torch.autograd.backward(list(seeded), list(seeded.values()))
