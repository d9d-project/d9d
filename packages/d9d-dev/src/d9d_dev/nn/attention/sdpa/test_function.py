import pytest
import torch
from d9d.nn.attention.sdpa import SdpaQueries, merge_sdpa_outputs, sdpa
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig, SdpaParameters
from d9d.nn.attention.sdpa.backend.impl.eager import EagerSdpa

from d9d_dev.nn.attention.sdpa.helpers import (
    CAUSAL,
    RAGGED,
    assert_results_close,
    build_inputs,
    dense_attention,
    run_sdpa,
)
from d9d_dev.nn.helper import forward_tolerance_for

# Near keys within a window of 4 and far keys from 4 positions back. Together they are causal attention.
_NEAR_FAR = ((3, 0), (None, -4))


@pytest.mark.local
@pytest.mark.parametrize("case", [CAUSAL, RAGGED])
@pytest.mark.parametrize("sink", [None, "per_head", "per_query"])
@pytest.mark.parametrize("read_lse", [False, True])
def test_key_blocks_and_sink_make_one_softmax(case, sink, read_lse) -> None:
    sink_shape = {None: None, "per_head": (case.num_heads, 1), "per_query": (case.num_heads, sum(case.lengths_q))}
    backend = EagerSdpa(EagerSdpaBackendConfig(), SdpaParameters(window_sizes=_NEAR_FAR, needs_lse_gradient=read_lse))
    inputs = build_inputs(case, torch.float32, sink_shape[sink])

    tolerance = forward_tolerance_for(torch.float32)
    assert_results_close(
        run_sdpa(backend, case, inputs, read_lse, window_sizes=_NEAR_FAR),
        dense_attention(case, inputs, read_lse),
        atol=tolerance.atol,
        rtol=tolerance.rtol,
    )


@pytest.mark.local
def test_rejects_no_blocks() -> None:
    backend = EagerSdpa(EagerSdpaBackendConfig(), SdpaParameters(window_sizes=()))
    queries = SdpaQueries(torch.zeros(1, 1, 8), torch.tensor([0, 1], dtype=torch.int32), 1, 1.0, None, None)
    with pytest.raises(ValueError, match="at least one key block"):
        sdpa(queries, [], backend)
    with pytest.raises(ValueError, match="at least one output"):
        merge_sdpa_outputs([])
