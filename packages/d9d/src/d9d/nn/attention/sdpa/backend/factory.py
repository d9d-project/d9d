import importlib.util
import os

import torch
from pydantic import TypeAdapter

from .config import (
    AnySdpaBackendConfig,
    EagerSdpaBackendConfig,
    FlashAttention4SdpaBackendConfig,
    TorchSdpaBackendConfig,
)
from .protocol import SdpaBackend

_ENV_VAR = "D9D_BACKEND_AUTO_SDPA"


def _auto_detect_sdpa_backend() -> AnySdpaBackendConfig:
    forced = os.environ.get(_ENV_VAR)

    if forced is not None:
        return TypeAdapter(AnySdpaBackendConfig).validate_json(forced)

    capability = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)

    # FA4 installs flash_attn.cute into the flash_attn namespace package. find_spec() of a submodule raises if its
    # parent package is missing. The backward pass of FA4 runs from compute capability 9.0.
    if (
        capability >= (9, 0)
        and importlib.util.find_spec("flash_attn") is not None
        and importlib.util.find_spec("flash_attn.cute") is not None
    ):
        return FlashAttention4SdpaBackendConfig()

    # The FlashAttention kernel of PyTorch runs from compute capability 8.0.
    if capability >= (8, 0):
        return TorchSdpaBackendConfig()

    return EagerSdpaBackendConfig()


def build_sdpa_backend(backend_config: AnySdpaBackendConfig | None) -> SdpaBackend[None, None]:
    """Builds the SDPA backend for the given configuration.

    If ``backend_config`` is ``None``, the backend config is read from the ``D9D_BACKEND_AUTO_SDPA``
    environment variable (a JSON backend config). If the variable is not set, the factory picks the first
    backend that the installed packages and the GPU allow: FlashAttention 4 on a GPU of compute capability 9.0 or
    higher, PyTorch on a GPU of compute capability 8.0 or higher, eager. A backend raises at a call that its kernel
    cannot run.

    Args:
        backend_config: Explicit SDPA backend configuration, or ``None`` to auto-detect.

    Returns:
        The SDPA backend.

    Raises:
        ValueError: If the backend configuration type is unknown.
    """
    resolved = backend_config if backend_config is not None else _auto_detect_sdpa_backend()

    match resolved:
        case FlashAttention4SdpaBackendConfig():
            from .impl.flash4 import FlashAttention4Sdpa  # ruff: ignore[import-outside-top-level]

            return FlashAttention4Sdpa()
        case TorchSdpaBackendConfig():
            from .impl.torch_sdpa import TorchSdpa  # ruff: ignore[import-outside-top-level]

            return TorchSdpa()
        case EagerSdpaBackendConfig():
            from .impl.eager import EagerSdpa  # ruff: ignore[import-outside-top-level]

            return EagerSdpa()
        case _:
            raise ValueError(f"Unknown SDPA backend config ({resolved}).")
