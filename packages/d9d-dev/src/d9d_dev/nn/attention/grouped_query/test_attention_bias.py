import pytest
import torch
from d9d.nn.attention import GroupedQueryAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from torch.testing import assert_close


@pytest.mark.local
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_large_finite_fp32_bias_keeps_its_differences(device):
    # Rounding a bias of -80000 to fp16 would erase the difference of 1 between the two keys.
    layer = GroupedQueryAttention(
        8, 1, 1, 8, None, AttentionWindow(None, 0), RotaryEmbeddingStyle.HALF, sdpa_backend=EagerSdpaBackendConfig()
    ).to(device, torch.float16)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.k_proj.weight.zero_()
        layer.v_proj.weight.copy_(torch.eye(8))
        layer.o_proj.weight.copy_(torch.eye(8))
    x = torch.eye(8, device=device, dtype=torch.float16)[:2].unsqueeze(0)
    rope = (x.new_ones(1, 2, 8), x.new_zeros(1, 2, 8))
    bias = torch.tensor([-80001.0, -80000.0], device=device)
    y = layer(x, rope, None, attention_mask=bias)
    assert_close(y[0, 0], x[0, 0])
    assert_close(y[0, 1, :2], bias.softmax(-1).half())
