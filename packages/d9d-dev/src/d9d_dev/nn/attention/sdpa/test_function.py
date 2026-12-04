import dataclasses

import pytest
import torch
from d9d.nn.attention.sdpa import (
    SdpaGradients,
    SdpaKeyBlock,
    SdpaOutput,
    SdpaQueries,
    merge_sdpa_outputs,
    sdpa,
)
from d9d.nn.attention.sdpa.backend import SdpaBackend

from d9d_dev.nn.attention.sdpa.helpers import (
    CAUSAL,
    DEVICE,
    RAGGED,
    assert_results_close,
    build_inputs,
    dense_attention,
    eager_backend,
    run_sdpa,
)

# Near keys within a window of 4 and far keys from 4 positions back. Together they are causal attention.
_NEAR_FAR = ((3, 0), (None, -4))


@pytest.mark.local
@pytest.mark.parametrize("case", [CAUSAL, RAGGED])
@pytest.mark.parametrize("sink", [None, "per_head", "per_query"])
@pytest.mark.parametrize("read_lse", [False, True])
def test_key_blocks_and_sink_make_one_softmax(case, sink, read_lse) -> None:
    sink_shape = {None: None, "per_head": (case.num_heads, 1), "per_query": (case.num_heads, sum(case.lengths_q))}
    inputs = build_inputs(case, torch.float32, sink_shape[sink])

    assert_results_close(
        run_sdpa(eager_backend(_NEAR_FAR, read_lse), case, inputs, read_lse, window_sizes=_NEAR_FAR),
        dense_attention(case, inputs, read_lse),
        torch.float32,
    )


class _ScalingKernel(SdpaBackend[torch.Tensor, torch.Tensor]):
    """A kernel that scales each query and head by ``query_inputs`` and all keys by ``common_inputs``."""

    def __init__(self, backend: SdpaBackend[None, None]) -> None:
        self._backend = backend

    def _scaled(
        self, queries: SdpaQueries[torch.Tensor, torch.Tensor], keys: SdpaKeyBlock
    ) -> tuple[SdpaQueries[None, None], SdpaKeyBlock]:
        plain = SdpaQueries(
            query=queries.query * queries.query_inputs,
            cu_seqlens_q=queries.cu_seqlens_q,
            max_seqlen_q=queries.max_seqlen_q,
            scale=queries.scale,
            query_inputs=None,
            common_inputs=None,
        )
        return plain, dataclasses.replace(keys, key=keys.key * queries.common_inputs)

    def forward(self, queries: SdpaQueries[torch.Tensor, torch.Tensor], keys: SdpaKeyBlock) -> SdpaOutput:
        return self._backend.forward(*self._scaled(queries, keys))

    def backward(self, queries, keys, merged, grad_out, grad_lse) -> SdpaGradients[torch.Tensor, torch.Tensor]:
        grads = self._backend.backward(*self._scaled(queries, keys), merged, grad_out, grad_lse)
        return SdpaGradients(
            query=grads.query * queries.query_inputs,
            key=grads.key * queries.common_inputs,
            value=grads.value,
            query_inputs=(grads.query * queries.query).sum(dim=-1, keepdim=True),
            common_inputs=(grads.key * keys.key).sum(),
        )


@pytest.mark.local
@pytest.mark.parametrize("read_lse", [False, True])
def test_extra_inputs_get_gradients_over_all_blocks(read_lse) -> None:
    case = RAGGED
    inputs = build_inputs(case, torch.float32)
    query_scale = torch.rand(sum(case.lengths_q), case.num_heads, 1, device=DEVICE).add(0.5).requires_grad_()
    key_scale = torch.tensor(1.5, device=DEVICE, requires_grad=True)
    wrt = [*inputs.leaves(), query_scale, key_scale]

    actual = run_sdpa(
        _ScalingKernel(eager_backend(_NEAR_FAR, read_lse)),
        case,
        inputs,
        read_lse,
        window_sizes=_NEAR_FAR,
        query_inputs=query_scale,
        common_inputs=key_scale,
        wrt=wrt,
    )
    scaled = dataclasses.replace(inputs, query=inputs.query * query_scale, key=inputs.key * key_scale)
    assert_results_close(actual, dense_attention(case, scaled, read_lse, wrt=wrt), torch.float32)


@pytest.mark.local
def test_rejects_invalid_calls() -> None:
    backend = eager_backend(())
    queries = SdpaQueries(torch.zeros(1, 1, 8), torch.tensor([0, 1], dtype=torch.int32), 1, 1.0, None, None)
    empty_window = SdpaKeyBlock(torch.zeros(1, 1, 8), torch.zeros(1, 1, 8), torch.tensor([0, 1]), 1, 0, (2, -3))
    with pytest.raises(ValueError, match="at least one key block"):
        sdpa(queries, [], backend)
    with pytest.raises(ValueError, match="is empty"):
        sdpa(queries, [empty_window], backend)
    with pytest.raises(ValueError, match="at least one output"):
        merge_sdpa_outputs([])
