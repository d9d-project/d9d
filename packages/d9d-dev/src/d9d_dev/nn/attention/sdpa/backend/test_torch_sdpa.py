import dataclasses

import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import TorchSdpaBackendConfig, build_sdpa_backend

from d9d_dev.nn.attention.sdpa.helpers import (
    FEW_KEYS,
    RAGGED,
    TORCH_CASES,
    assert_matches_eager,
    build_inputs,
    run_sdpa,
)


@pytest.mark.local
@pytest.mark.parametrize("case", TORCH_CASES)
# A sink makes the backward pass take a merged output that the kernel did not compute.
@pytest.mark.parametrize("sink", [None, "per_query"])
def test_matches_eager(case, sink) -> None:
    assert_matches_eager(build_sdpa_backend(TorchSdpaBackendConfig()), case, read_lse=False, sink=sink)


@pytest.mark.local
@pytest.mark.parametrize(
    ("case", "dtype", "read_lse", "match"),
    [
        # A negative right side would read as unbounded.
        (dataclasses.replace(RAGGED, window=AttentionWindow(None, -4)), torch.bfloat16, False, "cannot run"),
        (dataclasses.replace(RAGGED, window=AttentionWindow(3, 0), keys_behind=4), torch.bfloat16, False, "cannot run"),
        # The kernel would replace the right side and let early queries see later keys.
        (FEW_KEYS, torch.bfloat16, False, "cannot run"),
        (RAGGED, torch.bfloat16, True, "cannot take the gradient"),
        (RAGGED, torch.float32, False, "needs torch.float16 or torch.bfloat16"),
    ],
)
def test_rejects_call_it_cannot_run(case, dtype, read_lse, match) -> None:
    with pytest.raises(ValueError, match=match):
        run_sdpa(build_sdpa_backend(TorchSdpaBackendConfig()), case, build_inputs(case, dtype), read_lse)
