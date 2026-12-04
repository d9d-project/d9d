import dataclasses
from collections.abc import Sequence
from typing import Any, cast

import torch

from d9d.pytree import PyTreeSpec, TensorTree, tree_flatten, tree_unflatten

from .backend import SdpaBackend
from .merge import merge_sdpa_outputs, sdpa_sink_gradient
from .types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries, TCommonInputs, TQueryInputs
from .window import validate_window_size


@dataclasses.dataclass(frozen=True)
class _InputLayout:
    """The order of the differentiable tensors that ``_SdpaFunction`` takes as separate arguments.

    Autograd tracks only tensors passed directly to ``apply()``, so the inputs are flattened in this order: the
    query, the leaves of ``query_inputs``, the leaves of ``common_inputs``, the key and the value of every block,
    and the sink.
    """

    queries: SdpaQueries[Any, Any]
    keys: tuple[SdpaKeyBlock, ...]
    query_inputs_spec: PyTreeSpec
    num_query_inputs: int
    common_inputs_spec: PyTreeSpec
    num_common_inputs: int
    has_sink: bool

    @staticmethod
    def _tensor_leaves(tree: TensorTree | None) -> tuple[list[torch.Tensor], PyTreeSpec]:
        leaves, spec = tree_flatten(tree)
        return cast(list[torch.Tensor], leaves), spec

    @classmethod
    def flatten(
        cls, queries: SdpaQueries[Any, Any], keys: Sequence[SdpaKeyBlock], sink: torch.Tensor | None
    ) -> tuple["_InputLayout", list[torch.Tensor]]:
        query_inputs, query_inputs_spec = cls._tensor_leaves(queries.query_inputs)
        common_inputs, common_inputs_spec = cls._tensor_leaves(queries.common_inputs)
        tensors = [queries.query, *query_inputs, *common_inputs]
        for block in keys:
            tensors += [block.key, block.value]
        if sink is not None:
            tensors.append(sink)
        # The templates keep only the metadata. The tensors go through save_for_backward(), so that saved tensor
        # hooks, e.g. activation offloading, see them.
        placeholder = queries.query.new_empty(0)
        layout = cls(
            queries=dataclasses.replace(queries, query=placeholder, query_inputs=None, common_inputs=None),
            keys=tuple(dataclasses.replace(block, key=placeholder, value=placeholder) for block in keys),
            query_inputs_spec=query_inputs_spec,
            num_query_inputs=len(query_inputs),
            common_inputs_spec=common_inputs_spec,
            num_common_inputs=len(common_inputs),
            has_sink=sink is not None,
        )
        return layout, tensors

    def unflatten(
        self, tensors: Sequence[torch.Tensor]
    ) -> tuple[SdpaQueries[Any, Any], list[SdpaKeyBlock], torch.Tensor | None]:
        query, *rest = tensors
        query_inputs = rest[: self.num_query_inputs]
        rest = rest[self.num_query_inputs :]
        common_inputs = rest[: self.num_common_inputs]
        rest = rest[self.num_common_inputs :]

        queries = dataclasses.replace(
            self.queries,
            query=query,
            query_inputs=tree_unflatten(self.query_inputs_spec, query_inputs),
            common_inputs=tree_unflatten(self.common_inputs_spec, common_inputs),
        )
        keys = [dataclasses.replace(block, key=rest[2 * i], value=rest[2 * i + 1]) for i, block in enumerate(self.keys)]
        sink = rest[-1] if self.has_sink else None
        return queries, keys, sink


def _sum_leaves(trees: Sequence[TensorTree | None], num_leaves: int) -> list[torch.Tensor | None]:
    total: list[torch.Tensor | None] = [None] * num_leaves
    for tree in trees:
        if tree is None:
            continue
        leaves, _ = tree_flatten(tree)
        for i, leaf in enumerate(cast(list[torch.Tensor], leaves)):
            previous = total[i]
            total[i] = leaf if previous is None else previous + leaf
    return total


class _SdpaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, backend: SdpaBackend[Any, Any], layout: _InputLayout, *tensors: torch.Tensor) -> Any:
        queries, keys, sink = layout.unflatten(tensors)
        outputs = [backend.forward(queries, block) for block in keys]

        if len(outputs) == 1 and sink is None:
            merged = outputs[0]
        else:
            merged = merge_sdpa_outputs(outputs, sink)
            # Save and return the output in the dtype of the values, as a single kernel call does.
            merged = SdpaOutput(out=merged.out.to(keys[0].value.dtype), lse=merged.lse)

        ctx.save_for_backward(*tensors, merged.out, merged.lse)
        ctx.backend = backend
        ctx.layout = layout
        ctx.set_materialize_grads(False)
        return merged.out, merged.lse

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> Any:
        grad_out, grad_lse = grad_outputs
        backend: SdpaBackend[Any, Any] = ctx.backend
        layout: _InputLayout = ctx.layout
        *tensors, out, lse = ctx.saved_tensors
        queries, keys, sink = layout.unflatten(tensors)
        merged = SdpaOutput(out=out, lse=lse)

        if grad_out is None:
            grad_out = torch.zeros_like(out)

        gradients: list[SdpaGradients[Any, Any]] = [
            backend.backward(queries, block, merged, grad_out, grad_lse) for block in keys
        ]

        grad_query = gradients[0].query
        for gradient in gradients[1:]:
            grad_query = grad_query + gradient.query

        grad_inputs: list[torch.Tensor | None] = [grad_query]
        grad_inputs += _sum_leaves([g.query_inputs for g in gradients], layout.num_query_inputs)
        grad_inputs += _sum_leaves([g.common_inputs for g in gradients], layout.num_common_inputs)
        for gradient in gradients:
            grad_inputs += [gradient.key, gradient.value]
        if sink is not None:
            grad_inputs.append(sdpa_sink_gradient(merged, grad_out, grad_lse, sink))

        return None, None, *grad_inputs


def sdpa(
    queries: SdpaQueries[TQueryInputs, TCommonInputs],
    keys: Sequence[SdpaKeyBlock],
    backend: SdpaBackend[TQueryInputs, TCommonInputs],
    sink: torch.Tensor | None = None,
) -> SdpaOutput:
    """Computes one softmax of the queries over the visible keys of all blocks and the sink, with autograd.

    A query must not see the same key in two blocks. The function saves the inputs and the merged result for the
    backward pass, not the result of each block. The backend gets the gradient of the log-sum-exp only if the
    caller reads the returned log-sum-exp.

    Args:
        queries: The queries.
        keys: The key blocks.
        backend: The backend that computes each block.
        sink: The scaled score of a key with a zero value that every query sees, or ``None``. Shape:
            broadcastable to ``(num_heads, total_q)``, e.g. ``(num_heads, 1)`` for a sink per head.

    Returns:
        The output in the dtype of the values and the log-sum-exp.

    Raises:
        ValueError: If ``keys`` is empty, or the window of a block is empty.
    """
    if not keys:
        raise ValueError("sdpa() needs at least one key block.")
    for block in keys:
        validate_window_size(block.window_size)

    layout, tensors = _InputLayout.flatten(queries, keys, sink)
    out, lse = _SdpaFunction.apply(backend, layout, *tensors)
    return SdpaOutput(out=out, lse=lse)
