import dataclasses

import pytest
from d9d.nn.attention.sdpa.backend import FlashAttention4SdpaBackendConfig, SdpaParameters

from d9d_dev.nn.attention.sdpa.helpers import FEW_KEYS, FLASH2_CASES, RAGGED, assert_matches_eager

pytest.importorskip("flash_attn.cute")

from d9d.nn.attention.sdpa.backend.impl.flash4 import FlashAttention4Sdpa


@pytest.mark.local
@pytest.mark.parametrize(
    "case",
    [
        *FLASH2_CASES,
        # Windows that a FlashAttention 2 kernel cannot run.
        dataclasses.replace(RAGGED, window_size=(None, -4)),
        dataclasses.replace(RAGGED, window_size=(3, 0), keys_behind=4),
        dataclasses.replace(RAGGED, window_size=(6, -2), keys_behind=3),
        FEW_KEYS,
        dataclasses.replace(FEW_KEYS, window_size=(6, None)),
    ],
)
@pytest.mark.parametrize("read_lse", [False, True])
def test_matches_eager(case, read_lse) -> None:
    backend = FlashAttention4Sdpa(
        FlashAttention4SdpaBackendConfig(),
        SdpaParameters(window_sizes=(case.window_size,), needs_lse_gradient=read_lse),
    )
    assert_matches_eager(backend, case, read_lse)
