"""Shared validation and tiling helpers for sparse attention kernels."""

import torch
import triton
import triton.language as tl

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def validate_cuda_dtype(tensor: torch.Tensor, name: str) -> None:
    """Validates that a tensor is on CUDA with a supported floating-point dtype.

    Args:
        tensor: Tensor to validate.
        name: Argument name for error messages.

    Raises:
        ValueError: If the tensor is not on CUDA or has an unsupported dtype.
    """
    if tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on a CUDA device, got {tensor.device}.")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"{name} dtype ({tensor.dtype}) must be one of float16, bfloat16 or float32.")


def check_atomic_determinism(op_name: str) -> None:
    """Raises if PyTorch deterministic algorithms are enabled for an atomic backward kernel.

    Args:
        op_name: Operation name for error messages.

    Raises:
        RuntimeError: If deterministic algorithms are enabled.
    """
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError(f"{op_name} backward uses atomic additions and does not support deterministic algorithms.")


def split_head_dim(dim: int, max_dim: int = 768) -> tuple[int, int, int, int]:
    """Splits a head dimension into at most two power-of-two Triton tile widths.

    Dimensions up to 256 and powers of two up to ``max_dim`` use a single tile. Non-power-of-two
    dimensions above 256 (such as 576 in absorbed MLA) split into the largest power of two below
    ``dim`` plus a smaller tail tile to avoid rounding up to the next power of two.

    Args:
        dim: Head dimension to tile.
        max_dim: Maximum supported head dimension.

    Returns:
        Tuple ``(d_head, bd_head, d_tail, bd_tail)`` where ``d_tail`` is 0 when a single tile suffices.

    Raises:
        ValueError: If ``dim`` is outside ``[1, max_dim]``.
    """
    if not 1 <= dim <= max_dim:
        raise ValueError(f"Head dimension ({dim}) must be in [1, {max_dim}].")
    if dim <= 256:
        return dim, max(16, triton.next_power_of_2(dim)), 0, 16
    largest_pow2 = 1 << (dim.bit_length() - 1)
    if largest_pow2 == dim:
        return dim, dim, 0, 16
    tail = dim - largest_pow2
    return largest_pow2, largest_pow2, tail, max(16, triton.next_power_of_2(tail))


@triton.jit
def dot_fp32(lhs: tl.tensor, rhs: tl.tensor, use_ieee: tl.constexpr) -> tl.tensor:
    """Computes a matrix product with IEEE fp32 precision when inputs are fp32.

    Args:
        lhs: Left operand tile.
        rhs: Right operand tile.
        use_ieee: Whether to force IEEE fp32 precision instead of TF32.

    Returns:
        Matrix product accumulated in fp32.
    """
    if use_ieee:
        return tl.dot(lhs, rhs, input_precision="ieee")
    return tl.dot(lhs, rhs)


def index_strides(indices: torch.Tensor) -> tuple[int, int, int, int]:
    """Returns strides for indexing a selection by batch, query, KV head and slot.

    Args:
        indices: Selected positions shared across KV heads or selected per head.

    Returns:
        Four strides, with a zero head stride for shared selections.
    """
    if indices.ndim == 3:
        batch, query, slot = indices.stride()
        return batch, query, 0, slot
    batch, query, head, slot = indices.stride()
    return batch, query, head, slot


def launch_options(num_warps: int) -> dict[str, int]:
    """Builds Triton launch keyword arguments for a kernel call.

    Args:
        num_warps: Number of warps per Triton program.

    Returns:
        Launch options dictionary for unpacking into a Triton kernel call.
    """
    return {"num_warps": num_warps}


def alloc_optional_zeros(
    needed: bool, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Allocates a zero-filled tensor when requested.

    Args:
        needed: Whether to allocate the tensor.
        shape: Shape of the tensor to allocate.
        device: Target device.
        dtype: Target dtype.

    Returns:
        Zero-filled tensor when ``needed`` is ``True``, otherwise ``None``.
    """
    return torch.zeros(shape, device=device, dtype=dtype) if needed else None


def alloc_optional_empty(
    needed: bool, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Allocates an uninitialized tensor when requested.

    Args:
        needed: Whether to allocate the tensor.
        shape: Shape of the tensor to allocate.
        device: Target device.
        dtype: Target dtype.

    Returns:
        Uninitialized tensor when ``needed`` is ``True``, otherwise ``None``.
    """
    return torch.empty(shape, device=device, dtype=dtype) if needed else None


def ptr_or_fallback(tensor: torch.Tensor | None, fallback: torch.Tensor) -> torch.Tensor:
    """Returns a non-``None`` tensor pointer argument for disabled Triton branches.

    Args:
        tensor: Optional destination tensor.
        fallback: Dummy tensor passed when ``tensor`` is ``None``.

    Returns:
        ``tensor`` when not ``None``, otherwise ``fallback``.
    """
    return fallback if tensor is None else tensor


def cast_optional(tensor: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    """Casts an optional tensor to ``dtype``.

    Args:
        tensor: Tensor to cast, or ``None``.
        dtype: Destination dtype.

    Returns:
        Cast tensor when ``tensor`` is not ``None``, otherwise ``None``.
    """
    return None if tensor is None else tensor.to(dtype)
