"""Optional DeepSelect routing for CUDA builds that include the target architecture."""

import os
from collections.abc import Callable
from importlib import import_module
from typing import Literal

import torch


def _torch_topk(scores: torch.Tensor, count: int) -> torch.Tensor:
    values, indices = scores.topk(count, dim=-1, sorted=False)
    return indices.to(torch.int32).masked_fill_(values.isneginf(), -1)


def topk_backend() -> Literal["auto", "torch", "deepselect"]:
    """Returns the top-k backend that ``D9D_DSA_TOPK_BACKEND`` requests, ``"auto"`` if it is unset.

    Raises:
        ValueError: If the variable names an unknown backend.
    """
    backend = os.environ.get("D9D_DSA_TOPK_BACKEND", "auto")
    match backend:
        case "auto":
            return "auto"
        case "torch":
            return "torch"
        case "deepselect":
            return "deepselect"
        case _:
            raise ValueError(
                f"Unknown top-k backend D9D_DSA_TOPK_BACKEND ({backend}). Expected auto, torch or deepselect."
            )


def topk_selector(
    device: torch.device, seq: int, count: int, *, prefix_width: int | None = None
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """Chooses a top-k implementation for full scores or a pruned key prefix.

    Args:
        device: Device of the scores.
        seq: Number of keys in a full score row.
        count: Upper bound of the number of keys to select.
        prefix_width: Number of keys in the pruned key prefix, or ``None`` if the scores cover all keys.

    Returns:
        A function that takes scores and a count and returns the int32 indices of the selected keys, with ``-1``
        for keys with a score of ``-inf``.

    Raises:
        ValueError: If the configured backend name is unknown.
        ImportError: If DeepSelect was explicitly requested and its extension could not be loaded.
    """
    backend = topk_backend()
    if backend == "torch" or device.type != "cuda" or torch.version.hip is not None or count > 4096 or seq >= 2**23:
        return _torch_topk
    # The upstream CUDA build ships SM100a and SM103a. A local SM90a build can be requested explicitly.
    if backend == "auto" and torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3)}:
        return _torch_topk
    try:
        # DeepSelect is no dependency of d9d-kernel, so a plain import would not resolve for the type checker.
        deep_select = import_module("deep_select")
    except ImportError:
        if backend == "deepselect":
            raise
        return _torch_topk
    alignment, _ = deep_select.get_stride_requirement()
    # Pruning changes the physical row width. Keep PyTorch's NaN ordering when the original fp32 row is unaligned.
    if prefix_width is not None and prefix_width * 4 % alignment:
        return _torch_topk

    def select(scores: torch.Tensor, count: int) -> torch.Tensor:
        # DeepSelect traps on NaNs. PyTorch ranks them alongside the largest scores.
        width = scores.size(-1)
        if width * scores.element_size() % alignment:
            return _torch_topk(scores, count)
        rows = scores.reshape(-1, width).contiguous()
        rows.nan_to_num_(nan=torch.inf, posinf=torch.inf, neginf=-torch.inf)
        with torch.cuda.device(device):
            values, indices = deep_select.topk(rows, count, indices_type=torch.int32)
        return indices.masked_fill_(values.isneginf(), -1).reshape(*scores.shape[:-1], count)

    return select
