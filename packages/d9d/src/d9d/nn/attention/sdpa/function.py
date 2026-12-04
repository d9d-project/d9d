import dataclasses
from collections.abc import Sequence
from typing import Any, cast

import torch

from d9d.pytree import PyTreeSpec, TensorTree, tree_flatten, tree_unflatten

from .backend import SdpaBackend
from .merge import merge_sdpa_outputs, sdpa_sink_gradient
from .types import SdpaKeyBlock, SdpaOutput, SdpaQueries, TCommonInputs, TQueryInputs

_Inputs = tuple[SdpaQueries[Any, Any], list[SdpaKeyBlock], torch.Tensor | None]


def _unflatten_inputs(spec: PyTreeSpec, leaves: list[Any]) -> _Inputs:
    return cast(_Inputs, tree_unflatten(spec, leaves))


def _add_gradients(
    inputs: TensorTree | None, total: TensorTree | None, gradient: TensorTree | None
) -> TensorTree | None:
    """Adds the gradients of extra inputs from one key block to their sum over the previous blocks.

    Returns:
        The new sum, in the structure of ``inputs``. ``gradient`` itself if ``total`` is ``None``.

    Raises:
        ValueError: If ``gradient`` has another structure than ``inputs``.
    """
    input_spec = tree_flatten(inputs)[1]
    leaves, spec = tree_flatten(gradient)
    if spec != input_spec:
        raise ValueError(
            f"The backend returned gradients of the structure ({spec}) for extra inputs of the structure "
            f"({input_spec}). Return a gradient for every tensor of the extra inputs."
        )
    if total is None:
        return gradient
    total_leaves = cast(list[torch.Tensor], tree_flatten(total)[0])
    return tree_unflatten(spec, [a + b for a, b in zip(total_leaves, cast(list[torch.Tensor], leaves), strict=True)])


class _SdpaFunction(torch.autograd.Function):
    """Autograd function of ``sdpa()``.

    Autograd tracks only tensors passed directly to ``apply()``, so ``sdpa()`` passes the leaves of all its inputs
    and their structure.
    """

    @staticmethod
    def forward(ctx: Any, backend: SdpaBackend[Any, Any], spec: PyTreeSpec, *leaves: Any) -> Any:
        queries, keys, sink = _unflatten_inputs(spec, list(leaves))
        outputs = [backend.forward(queries, block) for block in keys]

        if len(outputs) == 1 and sink is None:
            merged = outputs[0]
        else:
            # Save and return the output in the dtype of the values, as a single kernel call does.
            merged = merge_sdpa_outputs(outputs, sink, dtype=keys[0].value.dtype)

        # The tensors go through save_for_backward(), so that saved tensor hooks, e.g. activation offloading, see
        # them. The context keeps the other leaves, with None in place of a tensor: a PyTree never has a None leaf.
        ctx.save_for_backward(*(leaf for leaf in leaves if isinstance(leaf, torch.Tensor)), merged.out, merged.lse)
        ctx.leaves_without_tensors = [None if isinstance(leaf, torch.Tensor) else leaf for leaf in leaves]
        ctx.backend = backend
        ctx.spec = spec
        ctx.set_materialize_grads(False)
        return merged.out, merged.lse

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> Any:
        grad_out, grad_lse = grad_outputs
        backend: SdpaBackend[Any, Any] = ctx.backend
        *tensors, out, lse = ctx.saved_tensors
        saved = iter(tensors)
        leaves = [next(saved) if leaf is None else leaf for leaf in ctx.leaves_without_tensors]
        queries, keys, sink = _unflatten_inputs(ctx.spec, leaves)
        merged = SdpaOutput(out=out, lse=lse)

        if grad_out is None:
            grad_out = torch.zeros_like(out)

        # Sum the query gradients block by block, so that only one block keeps its gradients alive at a time.
        grad_query: torch.Tensor | None = None
        grad_query_inputs: TensorTree | None = None
        grad_common_inputs: TensorTree | None = None
        grad_keys: list[SdpaKeyBlock] = []
        for block in keys:
            gradient = backend.backward(queries, block, merged, grad_out, grad_lse)
            grad_query = gradient.query if grad_query is None else grad_query + gradient.query
            grad_query_inputs = _add_gradients(queries.query_inputs, grad_query_inputs, gradient.query_inputs)
            grad_common_inputs = _add_gradients(queries.common_inputs, grad_common_inputs, gradient.common_inputs)
            grad_keys.append(dataclasses.replace(block, key=gradient.key, value=gradient.value))

        # The gradients in the structure of the inputs. The fields without a gradient keep their input values, and
        # needs_input_grad drops them below.
        grad_queries = dataclasses.replace(
            queries, query=grad_query, query_inputs=grad_query_inputs, common_inputs=grad_common_inputs
        )
        grad_sink = sdpa_sink_gradient(merged, grad_out, grad_lse, sink) if sink is not None else None
        grad_leaves, _ = tree_flatten((grad_queries, grad_keys, grad_sink))

        return (
            None,
            None,
            *(grad if needed else None for grad, needed in zip(grad_leaves, ctx.needs_input_grad[2:], strict=True)),
        )


def sdpa(
    queries: SdpaQueries[TQueryInputs, TCommonInputs],
    keys: Sequence[SdpaKeyBlock],
    backend: SdpaBackend[TQueryInputs, TCommonInputs],
    sink: torch.Tensor | None = None,
) -> SdpaOutput:
    """Computes one softmax of the queries over the visible keys of all blocks and the sink, with autograd.

    A query must not see the same key in two blocks. The backend gets the gradient of the log-sum-exp only if the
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
        ValueError: If ``keys`` is empty.
    """
    if not keys:
        raise ValueError("sdpa() needs at least one key block.")

    leaves, spec = tree_flatten((queries, list(keys), sink))
    out, lse = _SdpaFunction.apply(backend, spec, *leaves)
    return SdpaOutput(out=out, lse=lse)
