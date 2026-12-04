import dataclasses

import pytest
import torch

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
        dataclasses.replace(RAGGED, window_size=(None, None)),
        dataclasses.replace(RAGGED, window_size=(3, 2)),
        # Only the keys at least 4 positions back.
        dataclasses.replace(RAGGED, window_size=(None, -4)),
        dataclasses.replace(RAGGED, window_size=(6, -2), keys_behind=3),
        dataclasses.replace(RAGGED, keys_behind=4),
        FEW_KEYS,
        dataclasses.replace(FEW_KEYS, window_size=(6, None)),
    ],
)
@pytest.mark.parametrize("read_lse", [False, True])
def test_matches_dense_attention(case, read_lse) -> None:
    backend = eager_backend((case.window_size,), read_lse)
    inputs = build_inputs(case, torch.float32)

    assert_results_close(
        run_sdpa(backend, case, inputs, read_lse), dense_attention(case, inputs, read_lse), torch.float32
    )


@pytest.mark.local
def test_rejects_empty_window() -> None:
    with pytest.raises(ValueError, match="is empty"):
        eager_backend(((2, -3),))
