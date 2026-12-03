import itertools

import pytest
import torch
from d9d.nn.attention.sdpa.config import EagerSdpaBackendConfig, SdpaParameters
from d9d.nn.attention.sdpa.impl.eager import EagerSdpa

from d9d_dev.nn.attention.sdpa.helpers import DEVICE, build_qkv, build_varlen
from d9d_dev.nn.helper.tolerances import forward_tolerance_for


@pytest.mark.local
@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize("window_size", [(None, None), (3, 0)])
@pytest.mark.parametrize("segment_lengths", [[5, 3, 8], [1, 15], [16]])
def test_varlen_matches_separate_segments(segment_lengths, window_size, is_causal) -> None:
    num_heads, head_dim = 4, 64
    scale = head_dim**-0.5
    backend = EagerSdpa(EagerSdpaBackendConfig(), SdpaParameters(num_sinks=None, window_size=window_size)).to(DEVICE)
    q, k, v = build_qkv(1, sum(segment_lengths), num_heads, num_heads, head_dim, torch.float32)
    varlen = build_varlen(segment_lengths)

    concatenated = backend(q, k, v, attention_mask=None, varlen=varlen, is_causal=is_causal, scale=scale)

    bounds = varlen.cu_seqlens.tolist()
    separate = torch.cat(
        [
            backend(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                attention_mask=None,
                varlen=None,
                is_causal=is_causal,
                scale=scale,
            )
            for start, end in itertools.pairwise(bounds)
        ],
        dim=1,
    )

    tolerance = forward_tolerance_for(torch.float32)
    torch.testing.assert_close(concatenated, separate, atol=tolerance.atol, rtol=tolerance.rtol)
