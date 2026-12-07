import torch
import torch.nn.functional as F


def round_up(size: int, multiple: int) -> int:
    """Rounds a size up to a multiple.

    Returns:
        The smallest multiple of ``multiple`` that is at least ``size``.
    """
    return -(-size // multiple) * multiple


def pad_last_dim(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Pads the last dimension of a tensor with zeros.

    Zero padding of a head dimension does not change attention: it adds zero to the scores and gives zero output
    columns.

    Returns:
        The tensor with the last dimension ``size``.
    """
    pad = size - tensor.shape[-1]
    return F.pad(tensor, (0, pad)) if pad else tensor


def unpad_last_dim(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Removes the padding of the last dimension of a tensor.

    Returns:
        A contiguous copy with the last dimension ``size`` if the tensor is padded, else the tensor.
    """
    # A copy, not a view: it lets the padded tensor be freed before sdpa() saves the output for the backward pass.
    return tensor[..., :size].contiguous() if tensor.shape[-1] != size else tensor
