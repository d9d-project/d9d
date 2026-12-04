import torch
import torch.nn.functional as F

from ..config import SdpaParameters
from ..types import SdpaKeyBlock, SdpaQueries
from ..window import Flash2WindowArgs, flash2_serves, flash2_window_args, validate_window_size


def reject_extra_inputs(queries: SdpaQueries, backend_name: str) -> None:
    """Checks that the queries carry no extra kernel inputs.

    Raises:
        ValueError: If ``query_inputs`` or ``common_inputs`` is set.
    """
    if queries.query_inputs is not None or queries.common_inputs is not None:
        raise ValueError(
            f"The {backend_name} backend takes no query_inputs or common_inputs. Use a backend of your own kernel."
        )


def kernel_head_dim(queries: SdpaQueries, keys: SdpaKeyBlock, multiple: int) -> int:
    """Computes one head dimension for the queries, keys and values of a FlashAttention kernel.

    The kernels need the same head dimension for all three, rounded up to ``multiple``. Zero padding does not change
    the result: it adds zero to the scores and gives zero output columns.

    Returns:
        The head dimension to pad to.
    """
    head_dim = max(queries.query.shape[-1], keys.value.shape[-1])
    return -(-head_dim // multiple) * multiple


def pad_head_dim(tensor: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Pads the last dimension of a tensor with zeros.

    Returns:
        The tensor with the last dimension ``head_dim``.
    """
    pad = head_dim - tensor.shape[-1]
    return F.pad(tensor, (0, pad)) if pad else tensor


def unpad_head_dim(tensor: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Removes the zero padding of the last dimension of a tensor.

    Returns:
        A contiguous copy with the last dimension ``head_dim`` if the tensor is padded, else the tensor. The copy
        lets the padded tensor be freed, e.g. before ``sdpa()`` saves the output for the backward pass.
    """
    return tensor[..., :head_dim].contiguous() if tensor.shape[-1] != head_dim else tensor


def lse_from_flash2(lse: torch.Tensor) -> torch.Tensor:
    """Converts the log-sum-exp of a FlashAttention 2 kernel to the convention of d9d.

    Returns:
        The log-sum-exp with ``-inf``, not ``+inf``, for a query that sees no key.
    """
    return lse.masked_fill(lse == float("inf"), float("-inf"))


def lse_to_flash2(lse: torch.Tensor) -> torch.Tensor:
    """Converts a log-sum-exp to the convention of a FlashAttention 2 kernel.

    Returns:
        The log-sum-exp with ``+inf`` for a query that sees no key, so that its probabilities are
        ``exp(-inf - inf) = 0``, not NaN.
    """
    return lse.masked_fill(lse == float("-inf"), float("inf")).contiguous()


def check_flash2_params(params: SdpaParameters, backend_name: str) -> None:
    """Checks that a backend with a FlashAttention 2 kernel serves a layer.

    Raises:
        ValueError: If a window is empty, the kernel cannot run a window at ``end_distance`` 0, or the layer needs the
            gradient of the log-sum-exp.
    """
    for window_size in params.window_sizes:
        validate_window_size(window_size)
    if not flash2_serves(params.window_sizes, params.needs_lse_gradient):
        raise ValueError(
            f"The {backend_name} backend cannot serve window_sizes ({params.window_sizes}) with needs_lse_gradient "
            f"({params.needs_lse_gradient}). It needs -right <= 0 <= left and no gradient of the log-sum-exp. "
            f"Use the FlashAttention 4 or eager backend."
        )


def flash2_args_for(queries: SdpaQueries, keys: SdpaKeyBlock, backend_name: str) -> Flash2WindowArgs:
    """Returns the mask arguments of a FlashAttention 2 kernel for a key block.

    Raises:
        ValueError: If the kernel cannot run the window of the block for these segments.
    """
    validate_window_size(keys.window_size)
    args = flash2_window_args(keys.window_size, keys.end_distance, queries.max_seqlen_q, keys.max_seqlen_k)
    if args is None:
        raise ValueError(
            f"The {backend_name} backend cannot run window_size ({keys.window_size}) at end_distance "
            f"({keys.end_distance}) with max_seqlen_q ({queries.max_seqlen_q}) and max_seqlen_k "
            f"({keys.max_seqlen_k}). It needs -right <= end_distance <= left, and a window that reaches the first "
            f"key of every query. Use the FlashAttention 4 or eager backend."
        )
    return args


def reject_lse_gradient(grad_lse: torch.Tensor | None, backend_name: str) -> None:
    """Checks that the backward pass gets no gradient of the log-sum-exp.

    Raises:
        ValueError: If ``grad_lse`` is set.
    """
    if grad_lse is not None:
        raise ValueError(
            f"The {backend_name} backend cannot take the gradient of the log-sum-exp. Use the FlashAttention 4 or "
            f"eager backend."
        )
