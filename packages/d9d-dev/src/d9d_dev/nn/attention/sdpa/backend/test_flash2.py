import dataclasses

import pytest
import torch
from d9d.nn.attention.sdpa.backend import FlashAttention2SdpaBackendConfig, SdpaParameters

from d9d_dev.nn.attention.sdpa.helpers import (
    FEW_KEYS,
    FLASH2_CASES,
    RAGGED,
    assert_matches_eager,
    build_inputs,
    run_sdpa,
)

pytest.importorskip("flash_attn")

from d9d.nn.attention.sdpa.backend.impl.flash2 import FlashAttention2Sdpa


def _backend(window_size, needs_lse_gradient=False) -> FlashAttention2Sdpa:
    return FlashAttention2Sdpa(
        FlashAttention2SdpaBackendConfig(),
        SdpaParameters(window_sizes=(window_size,), needs_lse_gradient=needs_lse_gradient),
    )


@pytest.mark.local
@pytest.mark.parametrize("case", FLASH2_CASES)
def test_matches_eager(case) -> None:
    assert_matches_eager(_backend(case.window_size), case, read_lse=False)


@pytest.mark.local
@pytest.mark.parametrize(("window_size", "needs_lse_gradient"), [((None, -4), False), ((None, 0), True)])
def test_rejects_layer_it_cannot_serve(window_size, needs_lse_gradient) -> None:
    with pytest.raises(ValueError, match="cannot serve"):
        _backend(window_size, needs_lse_gradient)


@pytest.mark.local
@pytest.mark.parametrize(
    "case",
    [
        dataclasses.replace(RAGGED, window_size=(3, 0), keys_behind=4),
        # The kernel would replace the right side and let early queries see later keys.
        FEW_KEYS,
    ],
)
def test_rejects_window_it_cannot_run(case) -> None:
    with pytest.raises(ValueError, match="cannot run"):
        run_sdpa(_backend(case.window_size), case, build_inputs(case, torch.bfloat16), read_lse=False)
