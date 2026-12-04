import dataclasses

import pytest
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import FlashAttention4SdpaBackendConfig, SdpaParameters, build_sdpa_backend

from d9d_dev.nn.attention.sdpa.helpers import FEW_KEYS, FLASH2_CASES, RAGGED, assert_matches_eager

pytest.importorskip("flash_attn.cute")


@pytest.mark.local
@pytest.mark.parametrize(
    "case",
    [
        *FLASH2_CASES,
        # Windows that a FlashAttention 2 kernel cannot run.
        dataclasses.replace(RAGGED, window=AttentionWindow(None, -4)),
        dataclasses.replace(RAGGED, window=AttentionWindow(3, 0), keys_behind=4),
        dataclasses.replace(RAGGED, window=AttentionWindow(6, -2), keys_behind=3),
        FEW_KEYS,
        dataclasses.replace(FEW_KEYS, window=AttentionWindow(6, None)),
    ],
)
@pytest.mark.parametrize("read_lse", [False, True])
def test_matches_eager(case, read_lse) -> None:
    backend = build_sdpa_backend(
        SdpaParameters(windows=(case.window,), needs_lse_gradient=read_lse),
        FlashAttention4SdpaBackendConfig(),
    )
    assert_matches_eager(backend, case, read_lse)
