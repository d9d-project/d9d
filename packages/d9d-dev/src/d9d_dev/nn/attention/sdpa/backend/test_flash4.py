import dataclasses

import pytest
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import FlashAttention4SdpaBackendConfig, build_sdpa_backend

from d9d_dev.nn.attention.sdpa.helpers import FEW_KEYS, NEAR_FAR, RAGGED, TORCH_CASES, assert_matches_eager

pytest.importorskip("flash_attn.cute")


@pytest.mark.local
@pytest.mark.parametrize(
    "case",
    [
        *TORCH_CASES,
        # Windows that the PyTorch backend cannot run.
        dataclasses.replace(RAGGED, window=AttentionWindow(None, -4)),
        dataclasses.replace(RAGGED, window=AttentionWindow(3, 0), keys_behind=4),
        dataclasses.replace(RAGGED, window=AttentionWindow(6, -2), keys_behind=3),
        FEW_KEYS,
        dataclasses.replace(FEW_KEYS, window=AttentionWindow(6, None)),
    ],
)
@pytest.mark.parametrize("read_lse", [False, True])
# Several key blocks and a sink make the backward pass take a merged result that no kernel call computed.
@pytest.mark.parametrize(("windows", "sink"), [(None, None), (NEAR_FAR, "per_query")])
def test_matches_eager(case, read_lse, windows, sink) -> None:
    backend = build_sdpa_backend(FlashAttention4SdpaBackendConfig())
    assert_matches_eager(backend, case, read_lse, windows=windows, sink=sink)
