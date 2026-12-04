import importlib.util

import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import (
    EagerSdpaBackendConfig,
    FlashAttention2SdpaBackendConfig,
    FlashAttention4SdpaBackendConfig,
    SdpaParameters,
    TorchSdpaBackendConfig,
    build_sdpa_backend,
)
from d9d.nn.attention.sdpa.backend import factory as factory_mod

_ENV_VAR = "D9D_BACKEND_AUTO_SDPA"
# Auto-detection asks the FA2 backend whether it serves the layer, so it imports flash_attn.
_NEEDS_FLASH_ATTN = pytest.mark.skipif(
    importlib.util.find_spec("flash_attn") is None, reason="flash_attn is not installed"
)
_CAUSAL = SdpaParameters(windows=(AttentionWindow(None, 0),))


def _patch_specs(monkeypatch: pytest.MonkeyPatch, available: set[str]) -> None:
    def find_spec(name: str) -> object | None:
        # Like the real find_spec(), a submodule of a missing package raises.
        parent = name.split(".", maxsplit=1)[0]
        if parent != name and parent not in available:
            raise ModuleNotFoundError(name)
        return object() if name in available else None

    monkeypatch.setattr(factory_mod.importlib.util, "find_spec", find_spec)


def _eager_cls() -> type:
    from d9d.nn.attention.sdpa.backend.impl.eager import EagerSdpa

    return EagerSdpa


def _torch_cls() -> type:
    from d9d.nn.attention.sdpa.backend.impl.torch_sdpa import TorchSdpa

    return TorchSdpa


def _flash2_cls() -> type:
    pytest.importorskip("flash_attn")
    from d9d.nn.attention.sdpa.backend.impl.flash2 import FlashAttention2Sdpa

    return FlashAttention2Sdpa


def _flash4_cls() -> type:
    pytest.importorskip("flash_attn.cute")
    from d9d.nn.attention.sdpa.backend.impl.flash4 import FlashAttention4Sdpa

    return FlashAttention4Sdpa


@pytest.mark.local
@pytest.mark.parametrize(
    ("config", "expected_cls"),
    [
        (EagerSdpaBackendConfig(), _eager_cls),
        (TorchSdpaBackendConfig(), _torch_cls),
        (FlashAttention2SdpaBackendConfig(), _flash2_cls),
        (FlashAttention4SdpaBackendConfig(), _flash4_cls),
    ],
)
def test_explicit_dispatch(config, expected_cls) -> None:
    expected = expected_cls()
    backend = build_sdpa_backend(_CAUSAL, config)
    assert isinstance(backend, expected)


@pytest.mark.local
@pytest.mark.parametrize(
    ("payload", "expected_cls"),
    [
        ('{"kind": "eager"}', _eager_cls),
        ('{"kind": "torch"}', _torch_cls),
        ('{"kind": "flash_attention_2"}', _flash2_cls),
        ('{"kind": "flash_attention_4"}', _flash4_cls),
    ],
)
def test_env_var_override(monkeypatch: pytest.MonkeyPatch, payload: str, expected_cls) -> None:
    # With no explicit config, auto-detection reads the env var and builds it.
    expected = expected_cls()
    monkeypatch.setenv(_ENV_VAR, payload)
    backend = build_sdpa_backend(_CAUSAL, backend_config=None)
    assert isinstance(backend, expected)


@pytest.mark.local
@pytest.mark.parametrize(
    ("available", "capability", "windows", "needs_lse_gradient", "expected_cls"),
    [
        # Flash 4 wins whenever its kernel is present.
        ({"flash_attn", "flash_attn.cute"}, (8, 0), (AttentionWindow(None, -4),), True, _flash4_cls),
        # Flash 2 serves windows that do not skip keys next to the diagonal.
        ({"flash_attn"}, (8, 0), (AttentionWindow(8, 0), AttentionWindow(None, None)), False, _flash2_cls),
        # The PyTorch kernel when no flash package is present.
        (set(), (8, 0), (AttentionWindow(8, 0),), False, _torch_cls),
        # Eager when the GPU is too old for the PyTorch kernel.
        (set(), (7, 5), (AttentionWindow(8, 0),), False, _eager_cls),
        # Eager when a window skips keys next to the diagonal and only FA2 kernels are present.
        pytest.param(
            {"flash_attn"},
            (8, 0),
            (AttentionWindow(3, 0), AttentionWindow(None, -4)),
            False,
            _eager_cls,
            marks=_NEEDS_FLASH_ATTN,
        ),
        # Eager when the layer reads the log-sum-exp and only FA2 kernels are present.
        pytest.param({"flash_attn"}, (8, 0), (AttentionWindow(None, 0),), True, _eager_cls, marks=_NEEDS_FLASH_ATTN),
    ],
)
def test_auto_detect_priority(
    monkeypatch: pytest.MonkeyPatch, available, capability, windows, needs_lse_gradient, expected_cls
) -> None:
    # Auto-detection probes the installed flash packages and the GPU, which are faked here. The chosen backend is
    # then built through the public factory.
    monkeypatch.delenv(_ENV_VAR, raising=False)
    expected = expected_cls()
    _patch_specs(monkeypatch, available)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    backend = build_sdpa_backend(
        SdpaParameters(windows=windows, needs_lse_gradient=needs_lse_gradient),
        backend_config=None,
    )
    assert isinstance(backend, expected)
