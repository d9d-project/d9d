"""Scaled dot-product attention: the backends, their configurations and the merge of key blocks."""

from .config import (
    AnySdpaBackendConfig,
    EagerSdpaBackendConfig,
    FlashAttention2SdpaBackendConfig,
    FlashAttention4SdpaBackendConfig,
    SdpaParameters,
    TorchSdpaBackendConfig,
)
from .factory import build_sdpa_backend
from .function import sdpa
from .merge import merge_sdpa_outputs, sdpa_sink_gradient
from .protocol import SdpaBackend
from .types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries

__all__ = [
    "AnySdpaBackendConfig",
    "EagerSdpaBackendConfig",
    "FlashAttention2SdpaBackendConfig",
    "FlashAttention4SdpaBackendConfig",
    "SdpaBackend",
    "SdpaGradients",
    "SdpaKeyBlock",
    "SdpaOutput",
    "SdpaParameters",
    "SdpaQueries",
    "TorchSdpaBackendConfig",
    "build_sdpa_backend",
    "merge_sdpa_outputs",
    "sdpa",
    "sdpa_sink_gradient",
]
