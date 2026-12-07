import pytest
import torch
from d9d_kernel.dsa.pooled_scores import pooled_teacher_logits


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_pooled_teacher_matches_projected_dots(index_dtype: torch.dtype) -> None:
    torch.manual_seed(19)
    rows, seq, heads, dim = 67, 41, 16, 192
    q, k = (torch.randn(1, n, heads, 2 * dim, device="cuda", dtype=torch.bfloat16)[..., ::2] for n in (rows, seq))
    starts = torch.tensor([1, 5, 11, 15, 23, 31, 37], device="cuda").repeat_interleave(2)[::2]
    ids = torch.randint(-1, starts.numel(), (1, rows, 18), device="cuda", dtype=index_dtype)[..., ::2]
    ids[:, 0] = -1
    ids[:, 1, :4] = ids.new_tensor([0, 0, 1, 6])
    q[:, :, 0] = 1
    k[:, 1:5, 0] = -torch.inf
    k[:, 5, 0] = torch.inf
    k[:, 37, 1, 0] = torch.nan

    tokens = starts[ids[0].clamp_min(0).long()][..., None] + torch.arange(4, device=q.device)
    dots = (q[0, :, None, None].float() * k[0, tokens].float()).sum(-1)
    expected = (dots * 0.125).logsumexp(2).transpose(1, 2).masked_fill(ids[:, :, None] < 0, -torch.inf)
    actual = pooled_teacher_logits(q, k, ids, starts, 0.125)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5, equal_nan=True)
