import importlib.util
import os

import torch
from pydantic import TypeAdapter

from .config import (
    AnySdpaBackendConfig,
    EagerSdpaBackendConfig,
    FlashAttention2SdpaBackendConfig,
    FlashAttention4SdpaBackendConfig,
    SdpaParameters,
    TorchSdpaBackendConfig,
)
from .protocol import SdpaBackend

_ENV_VAR = "D9D_BACKEND_AUTO_SDPA"


def _has_torch_flash_kernel() -> bool:
    # The FlashAttention kernel of PyTorch runs on CUDA GPUs from compute capability 8.0.
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)


def _auto_detect_sdpa_backend(params: SdpaParameters) -> AnySdpaBackendConfig:
    forced = os.environ.get(_ENV_VAR)

    if forced is not None:
        return TypeAdapter(AnySdpaBackendConfig).validate_json(forced)

    # FlashAttention 2 and 4 both install the flash_attn package, and FA4 adds flash_attn.cute to it. find_spec()
    # of flash_attn.cute raises if flash_attn is missing.
    has_flash_attn = importlib.util.find_spec("flash_attn") is not None
    if has_flash_attn and importlib.util.find_spec("flash_attn.cute") is not None:
        return FlashAttention4SdpaBackendConfig()

    if has_flash_attn:
        from .impl.flash2 import FlashAttention2Sdpa  # ruff: ignore[import-outside-top-level]

        if FlashAttention2Sdpa.serves(params):
            return FlashAttention2SdpaBackendConfig()

    if _has_torch_flash_kernel():
        from .impl.torch_sdpa import TorchSdpa  # ruff: ignore[import-outside-top-level]

        if TorchSdpa.serves(params):
            return TorchSdpaBackendConfig()

    return EagerSdpaBackendConfig()


def build_sdpa_backend(
    params: SdpaParameters,
    backend_config: AnySdpaBackendConfig | None,
) -> SdpaBackend[None, None]:
    """Builds the SDPA backend for the given configuration.

    If ``backend_config`` is ``None``, the backend config is read from the ``D9D_BACKEND_AUTO_SDPA``
    environment variable (a JSON backend config). If the variable is not set, the factory picks the first
    installed backend that serves ``params``, in this order: FlashAttention 4, FlashAttention 2, PyTorch, eager.

    Args:
        params: Structural layer parameters the backend must support.
        backend_config: Explicit SDPA backend configuration, or ``None`` to auto-detect.

    Returns:
        The SDPA backend.

    Raises:
        ValueError: If the backend configuration type is unknown, or the backend cannot serve ``params``.
    """
    resolved = backend_config if backend_config is not None else _auto_detect_sdpa_backend(params)

    match resolved:
        case FlashAttention4SdpaBackendConfig():
            from .impl.flash4 import FlashAttention4Sdpa  # ruff: ignore[import-outside-top-level]

            return FlashAttention4Sdpa(resolved, params)
        case FlashAttention2SdpaBackendConfig():
            from .impl.flash2 import FlashAttention2Sdpa  # ruff: ignore[import-outside-top-level]

            return FlashAttention2Sdpa(resolved, params)
        case TorchSdpaBackendConfig():
            from .impl.torch_sdpa import TorchSdpa  # ruff: ignore[import-outside-top-level]

            return TorchSdpa(resolved, params)
        case EagerSdpaBackendConfig():
            from .impl.eager import EagerSdpa  # ruff: ignore[import-outside-top-level]

            return EagerSdpa(resolved, params)
        case _:
            raise ValueError(f"Unknown SDPA backend config ({resolved}).")
