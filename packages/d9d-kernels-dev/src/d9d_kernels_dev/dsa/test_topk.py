import os
from importlib.util import find_spec

import pytest
import torch
from d9d_kernels.dsa.topk import topk_selector


@pytest.mark.local
@pytest.mark.parametrize("backend", ["torch", "deepselect"])
def test_topk_keeps_only_valid_packed_keys(backend, monkeypatch):
    if backend == "deepselect":
        if find_spec("deep_select") is None or not torch.cuda.is_available():
            pytest.skip("Requires the optional DeepSelect CUDA extension.")
        if (
            torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}
            and os.getenv("D9D_DSA_TOPK_BACKEND") != backend
        ):
            pytest.skip("Requires a DeepSelect build for this architecture.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = torch.randn(2, 15, 2048, device=device)
    scores[:, :, :1000] = -torch.inf
    scores[:, 0] = -torch.inf
    scores[:, 1, 1002:] = -torch.inf
    scores[:, 2, 1400] = torch.nan
    count = 64
    monkeypatch.setenv("D9D_DSA_TOPK_BACKEND", backend)
    select = topk_selector(device, scores.size(-1), count)
    for width in (1792, 1793, 2048):
        prefix = scores[..., :width]
        expected = prefix.topk(count, dim=-1).values
        indices = select(prefix.clone(), count)
        assert indices.dtype == torch.int32
        values = prefix.gather(-1, indices.long().clamp_min(0)).masked_fill_(indices < 0, -torch.inf)
        torch.testing.assert_close(values.sort(descending=True).values, expected, equal_nan=True)
        assert torch.equal((indices == -1).sum(-1), expected.isneginf().sum(-1))
