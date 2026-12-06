import os
from importlib.util import find_spec

import pytest
import torch
from d9d_kernels.dsa.topk import topk_selector


@pytest.fixture(params=["torch", "deepselect"], autouse=True)
def _topk_backend(request, monkeypatch):
    backend = request.param
    if backend == "deepselect":
        if find_spec("deep_select") is None or not torch.cuda.is_available():
            pytest.skip("Requires the optional DeepSelect CUDA extension.")
        if (
            torch.cuda.get_device_capability() not in {(10, 0), (10, 3)}
            and os.getenv("D9D_DSA_TOPK_BACKEND") != backend
        ):
            pytest.skip("Requires a DeepSelect build for this architecture.")
    monkeypatch.setenv("D9D_DSA_TOPK_BACKEND", backend)


@pytest.mark.local
def test_topk_keeps_only_valid_packed_keys():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = torch.randn(2, 15, 2048, device=device)
    scores[:, :, :1000] = -torch.inf
    scores[:, 0] = -torch.inf
    scores[:, 1, 1002:] = -torch.inf
    scores[:, 2, 1400] = torch.nan
    count = 64
    select = topk_selector(device, scores.size(-1), count)
    for width in (1792, 1793, 2048):
        prefix = scores[..., :width]
        expected = prefix.topk(count, dim=-1).values
        indices = select(prefix.clone(), count)
        assert indices.dtype == torch.int32
        values = prefix.gather(-1, indices.long().clamp_min(0)).masked_fill_(indices < 0, -torch.inf)
        torch.testing.assert_close(values.sort(descending=True).values, expected, equal_nan=True)
        assert torch.equal((indices == -1).sum(-1), expected.isneginf().sum(-1))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize(("start", "rows", "count"), [(0, 147, 11), (171, 147, 11), (2011, 37, 32)])
def test_grouped_causal_topk_matches_dense_scores(start, rows, count):
    from d9d_kernels.dsa.scores import causal_index_scores, grouped_causal_topk

    batch, seq = 2, start + rows + 5
    q = torch.randn(batch, seq, 8, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q[:, :, 0]).contiguous()
    w = torch.randn_like(q[..., 0]).contiguous()
    w[0, start + 5] = 0  # Equal scores across groups.
    w[1, start + 6] = torch.nan
    # One NaN key among finite keys must survive the group-maximum pass.
    q[0, start + 7, :, 0] = 1
    w[0, start + 7] = 0
    k[0, 1, 0] = torch.inf
    width = start + rows
    scores = causal_index_scores(q, k, w, start, rows, key_count=width)
    indices = grouped_causal_topk(q, k, w, start, rows, width, count)

    assert indices.dtype == torch.int32
    ordered = indices.sort().values
    assert ((ordered[..., 1:] < 0) | (ordered[..., 1:] != ordered[..., :-1])).all()
    assert (indices <= torch.arange(start, width, device=q.device)[:, None]).all()
    values = scores.gather(-1, indices.long().clamp_min(0)).masked_fill_(indices < 0, -torch.inf)
    expected = scores.topk(count).values
    torch.testing.assert_close(values.sort(descending=True).values, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal((indices == -1).sum(-1), expected.isneginf().sum(-1))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_grouped_topk_preserves_nan_on_unaligned_prefix():
    from d9d_kernels.dsa.scores import grouped_causal_topk

    # An unaligned full prefix uses PyTorch, even if its pruned candidate rows would align for DeepSelect.
    width, count = 2049, 32
    q = torch.zeros(1, width, 8, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros_like(q[:, :, 0]).contiguous()
    w = torch.zeros_like(q[..., 0]).contiguous()
    q[0, -1, 0, 0] = q[0, -1, 1, 1] = 8
    w[0, -1, 1] = 1
    k[0, :, 1] = 1e38  # Head 1 overflows, giving every key a score of +inf.
    k[0, -1, 0] = 1e38  # The zero gate on head 0 makes the last score NaN.
    indices = grouped_causal_topk(q, k, w, width - 1, 1, width, count)
    assert (indices == width - 1).sum() == 1
