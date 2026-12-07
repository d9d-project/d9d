import pytest
import torch
from d9d_kernel.dsa import IndexedKeys
from d9d_kernel.dsa.selected_scores import selected_dots
from torch.nn.functional import scaled_dot_product_attention


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shared_key_gradients_accumulate_in_float32(dtype):
    n = 4096
    q = torch.ones(1, n, 1, 1, dtype=dtype)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q, requires_grad=True)
    ids = torch.zeros(1, n, 1, dtype=torch.int32)
    y = IndexedKeys(ids, None).attend(q, k, v, 1.0)
    (y.float().sum() + selected_dots(q, k, ids).sum()).backward()
    for grad in (k.grad, v.grad):
        assert grad[0, 0].item() == n
        assert grad[:, 1:].count_nonzero() == 0


@pytest.mark.local
@pytest.mark.parametrize("bias_shape", [(), (5,), (1, 4, 1, 5), (2, 1, 5, 1)])
def test_broadcast_bias_and_empty_rows(bias_shape):
    torch.manual_seed(3)
    q, k, v, bias = (
        torch.randn(shape, dtype=torch.float64, requires_grad=True)
        for shape in ((2, 5, 4, 3), (2, 5, 2, 3), (2, 5, 2, 4), bias_shape)
    )
    ids = torch.tensor([[-1, -1], [1, -1], [0, 2], [1, 2], [3, 0]]).expand(2, -1, -1)
    y = IndexedKeys(ids, bias).attend(q, k, v, 0.5)
    allowed = (ids[..., None] == torch.arange(5)).any(2).unsqueeze(1)
    mask = bias.expand(2, 4, 5, 5).masked_fill(~allowed, -torch.inf)
    ref = scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=0.5, enable_gqa=True
    ).transpose(1, 2)
    torch.testing.assert_close(y, ref)
    weight = torch.randn_like(y)
    for result, expected in zip(
        torch.autograd.grad(y, (q, k, v, bias), weight), torch.autograd.grad(ref, (q, k, v, bias), weight), strict=True
    ):
        torch.testing.assert_close(result, expected)


@pytest.mark.local
def test_padding_does_not_read_nonfinite_values():
    q = torch.ones(1, 2, 1, 1)
    k = torch.tensor([torch.nan, 3.0]).view_as(q)
    ids = torch.tensor([[[-1], [1]]])
    torch.testing.assert_close(IndexedKeys(ids, None).attend(q, k, k, 1.0), torch.tensor([0.0, 3.0]).view_as(q))
    torch.testing.assert_close(selected_dots(q, k[:, :0], ids), torch.zeros_like(q))
