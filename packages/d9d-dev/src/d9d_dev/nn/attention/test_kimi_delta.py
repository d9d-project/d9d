import pytest
import torch
from d9d.nn.attention import VarlenMetadata
from d9d.nn.attention.linear import KimiDeltaAttention


@pytest.mark.local
def test_kimi_delta_packed_outputs_and_gradients() -> None:
    torch.manual_seed(7)
    cpu = KimiDeltaAttention(96, 2, 64)
    gpu = KimiDeltaAttention(96, 2, 64).to("cuda", torch.bfloat16)
    gpu.load_state_dict(cpu.state_dict())
    cpu.load_state_dict(gpu.state_dict())
    x = torch.randn(1, 75, 96, dtype=torch.bfloat16).float().requires_grad_()
    device_x = x.detach().to("cuda", torch.bfloat16).requires_grad_()
    seq = VarlenMetadata(torch.tensor([0, 7, 7, 75], dtype=torch.int32, device="cuda"), 68)
    out = gpu(device_x, seq)
    ref = torch.cat([cpu(x[:, :7]), cpu(x[:, 7:])], dim=1)
    grad = torch.randn_like(out)
    ref.backward(grad.float().cpu())
    out.backward(grad)
    for first, second in [
        (out, ref),
        (device_x.grad, x.grad),
        *((a.grad, b.grad) for a, b in zip(gpu.parameters(), cpu.parameters(), strict=True)),
    ]:
        actual, expected = first.detach().float().cpu(), second.detach().float().cpu()
        assert (actual - expected).norm() <= 0.045 * expected.norm() + 1e-6


@pytest.mark.local
def test_empty_kimi_delta_backpropagates_zero() -> None:
    layer = KimiDeltaAttention(16, 2, 8)
    x = torch.empty(1, 0, 16)
    with torch.autocast("cpu", torch.bfloat16):
        out = layer(x, VarlenMetadata(torch.tensor([0, 0], dtype=torch.int32), 0))
    assert out.dtype == torch.bfloat16
    assert out.shape == x.shape
    out.sum().backward()
    for parameter in layer.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad) == 0
