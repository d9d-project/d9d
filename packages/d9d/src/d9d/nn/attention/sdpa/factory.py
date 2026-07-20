import importlib.util
import os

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


def _auto_detect_sdpa_backend(params: SdpaParameters) -> AnySdpaBackendConfig:
    forced = os.environ.get(_ENV_VAR)
    if forced is not None:
        return TypeAdapter(AnySdpaBackendConfig).validate_json(forced)

    has_sinks = params.num_sinks is not None
    has_window = params.window_size[0] is not None or params.window_size[1] is not None
    has_fa4 = importlib.util.find_spec("flash_attn.cute") is not None
    has_fa2 = importlib.util.find_spec("flash_attn") is not None

    # FA4: no explicit mask, but supports sinks, windows and packing.
    if has_fa4 and not params.needs_attention_mask:
        return FlashAttention4SdpaBackendConfig()

    # FA2: no explicit mask and no sinks, but supports windows and packing.
    if has_fa2 and not params.needs_attention_mask and not has_sinks:
        return FlashAttention2SdpaBackendConfig()

    # Torch SDPA: supports explicit masks, but no sinks, windows or packing.
    if not has_sinks and not has_window and not params.needs_varlen:
        return TorchSdpaBackendConfig()

    # Eager: the portable fallback that serves every capability.
    return EagerSdpaBackendConfig()


def build_sdpa_backend(
    params: SdpaParameters,
    backend_config: AnySdpaBackendConfig | None,
) -> SdpaBackend:
    """Builds the SDPA backend module for the given configuration.

    If ``backend_config`` is ``None``, the backend config is read from the ``D9D_BACKEND_AUTO_SDPA``
    environment variable (a JSON backend config). If the variable is not set, the factory picks the first
    installed backend that supports ``params``, in this order: FlashAttention 4, FlashAttention 2, PyTorch SDPA,
    eager.

    Args:
        params: Structural layer parameters the backend must support.
        backend_config: Explicit SDPA backend configuration, or ``None`` to auto-detect.

    Returns:
        The SDPA backend module.

    Raises:
        ValueError: If the backend configuration type is unknown.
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
