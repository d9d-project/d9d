import dataclasses
import importlib.util

import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import (
    FlashAttention2SdpaBackendConfig,
    SdpaParameters,
    TorchSdpaBackendConfig,
    build_sdpa_backend,
)

from d9d_dev.nn.attention.sdpa.helpers import (
    FEW_KEYS,
    FLASH2_CASES,
    RAGGED,
    assert_matches_eager,
    build_inputs,
    run_sdpa,
)

# Both backends run a FlashAttention 2 kernel, so they serve the same windows.
_CONFIGS = [
    pytest.param(TorchSdpaBackendConfig(), id="torch"),
    pytest.param(
        FlashAttention2SdpaBackendConfig(),
        id="flash_attention_2",
        marks=pytest.mark.skipif(importlib.util.find_spec("flash_attn") is None, reason="flash_attn is not installed"),
    ),
]


def _backend(config, window, needs_lse_gradient=False):
    return build_sdpa_backend(SdpaParameters(windows=(window,), needs_lse_gradient=needs_lse_gradient), config)


@pytest.mark.local
@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize("case", FLASH2_CASES)
def test_matches_eager(config, case) -> None:
    assert_matches_eager(_backend(config, case.window), case, read_lse=False)


@pytest.mark.local
@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize(
    ("window", "needs_lse_gradient"), [(AttentionWindow(None, -4), False), (AttentionWindow(None, 0), True)]
)
def test_rejects_layer_it_cannot_serve(config, window, needs_lse_gradient) -> None:
    with pytest.raises(ValueError, match="cannot serve"):
        _backend(config, window, needs_lse_gradient)


@pytest.mark.local
@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize(
    ("case", "read_lse", "match"),
    [
        (dataclasses.replace(RAGGED, window=AttentionWindow(3, 0), keys_behind=4), False, "cannot run"),
        # The kernel would replace the right side and let early queries see later keys.
        (FEW_KEYS, False, "cannot run"),
        (RAGGED, True, "cannot take the gradient"),
    ],
)
def test_rejects_call_it_cannot_run(config, case, read_lse, match) -> None:
    with pytest.raises(ValueError, match=match):
        run_sdpa(_backend(config, case.window), case, build_inputs(case, torch.bfloat16), read_lse)


@pytest.mark.local
def test_torch_rejects_float32() -> None:
    with pytest.raises(ValueError, match=r"needs torch.float16 or torch.bfloat16"):
        run_sdpa(
            _backend(TorchSdpaBackendConfig(), RAGGED.window),
            RAGGED,
            build_inputs(RAGGED, torch.float32),
            read_lse=False,
        )
