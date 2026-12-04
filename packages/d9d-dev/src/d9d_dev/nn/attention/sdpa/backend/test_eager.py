import dataclasses

import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow

from d9d_dev.nn.attention.sdpa.helpers import (
    CAUSAL,
    FEW_KEYS,
    RAGGED,
    assert_results_close,
    build_inputs,
    dense_attention,
    eager_backend,
    run_sdpa,
)


@pytest.mark.local
@pytest.mark.parametrize(
    "case",
    [
        CAUSAL,
        RAGGED,
        dataclasses.replace(RAGGED, window=AttentionWindow(None, None)),
        dataclasses.replace(RAGGED, window=AttentionWindow(3, 2)),
        # Only the keys at least 4 positions back.
        dataclasses.replace(RAGGED, window=AttentionWindow(None, -4)),
        dataclasses.replace(RAGGED, window=AttentionWindow(6, -2), keys_behind=3),
        dataclasses.replace(RAGGED, keys_behind=4),
        FEW_KEYS,
        dataclasses.replace(FEW_KEYS, window=AttentionWindow(6, None)),
    ],
)
@pytest.mark.parametrize("read_lse", [False, True])
def test_matches_dense_attention(case, read_lse) -> None:
    backend = eager_backend((case.window,), read_lse)
    inputs = build_inputs(case, torch.float32)

    assert_results_close(
        run_sdpa(backend, case, inputs, read_lse), dense_attention(case, inputs, read_lse), torch.float32
    )
