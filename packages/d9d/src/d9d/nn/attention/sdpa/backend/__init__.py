"""Scaled dot-product attention backends: the protocol, the built-in backends, their configurations and the factory."""

from .config import (
    AnySdpaBackendConfig,
    EagerSdpaBackendConfig,
    FlashAttention2SdpaBackendConfig,
    FlashAttention4SdpaBackendConfig,
    SdpaParameters,
    TorchSdpaBackendConfig,
)
from .factory import build_sdpa_backend
from .protocol import SdpaBackend

__all__ = [
    "AnySdpaBackendConfig",
    "EagerSdpaBackendConfig",
    "FlashAttention2SdpaBackendConfig",
    "FlashAttention4SdpaBackendConfig",
    "SdpaBackend",
    "SdpaParameters",
    "TorchSdpaBackendConfig",
    "build_sdpa_backend",
]
