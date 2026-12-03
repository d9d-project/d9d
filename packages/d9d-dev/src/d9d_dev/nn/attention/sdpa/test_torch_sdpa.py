import pytest
import torch
from d9d.nn.attention.sdpa.config import (
    SdpaParameters,
    TorchSdpaBackendConfig,
    TorchSdpaBackendType,
)
from d9d.nn.attention.sdpa.impl.torch_sdpa import TorchSdpa

from d9d_dev.nn.attention.sdpa.helpers import DEVICE, assert_matches_eager, build_qkv, build_varlen

_DTYPE = torch.float32


def _make_backend(backends=None):
    return TorchSdpa(TorchSdpaBackendConfig(backends=backends), SdpaParameters(num_sinks=None)).to(DEVICE)


@pytest.mark.local
def test_rejects_sinks() -> None:
    with pytest.raises(ValueError, match="learnable sinks"):
        TorchSdpa(TorchSdpaBackendConfig(), SdpaParameters(num_sinks=4))


@pytest.mark.local
def test_rejects_window() -> None:
    with pytest.raises(ValueError, match="sliding window"):
        TorchSdpa(TorchSdpaBackendConfig(), SdpaParameters(num_sinks=None, window_size=(8, 0)))


@pytest.mark.local
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [(8, 8), (8, 2), (8, 1)],
)
# PyTorch SDPA forbids an explicit mask together with is_causal=True, so that
# combination is excluded.
@pytest.mark.parametrize(
    ("is_causal", "use_mask"),
    [(True, False), (False, False), (False, True)],
)
def test_matches_eager(num_q_heads, num_kv_heads, is_causal, use_mask) -> None:
    assert_matches_eager(
        _make_backend(),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        is_causal=is_causal,
        dtype=_DTYPE,
        rtol=1e-4,
        atol=1e-4,
        use_mask=use_mask,
        check_contiguous=True,
    )


@pytest.mark.local
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads"),
    [(8, 8), (8, 2), (8, 1)],
)
@pytest.mark.parametrize("is_causal", [True, False])
def test_matches_eager_varlen(num_q_heads, num_kv_heads, is_causal) -> None:
    # The varlen path supports only fp16 and bf16.
    assert_matches_eager(
        _make_backend(),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=128,
        is_causal=is_causal,
        dtype=torch.bfloat16,
        rtol=5e-2,
        atol=5e-2,
        check_contiguous=True,
        segment_lengths=[40, 24, 64],
    )


@pytest.mark.local
def test_rejects_mask_with_varlen() -> None:
    seq_len, num_heads, head_dim = 8, 2, 64
    q, k, v = build_qkv(1, seq_len, num_heads, num_heads, head_dim, torch.bfloat16)
    mask = torch.zeros(1, num_heads, seq_len, seq_len, device=DEVICE, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="attention mask together with varlen"):
        _make_backend()(q, k, v, attention_mask=mask, varlen=build_varlen([seq_len]), is_causal=False, scale=1.0)


_BACKEND_TO_ATEN_OP = {
    TorchSdpaBackendType.MATH: "aten::_scaled_dot_product_attention_math",
    TorchSdpaBackendType.FLASH_ATTENTION: "aten::_scaled_dot_product_flash_attention",
    TorchSdpaBackendType.EFFICIENT_ATTENTION: "aten::_scaled_dot_product_efficient_attention",
    TorchSdpaBackendType.CUDNN_ATTENTION: "aten::_scaled_dot_product_cudnn_attention",
}


@pytest.mark.local
@pytest.mark.parametrize("backend_type", list(TorchSdpaBackendType))
def test_backends(backend_type) -> None:
    backend = _make_backend(backends=[backend_type])

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        assert_matches_eager(
            backend.to(DEVICE),
            num_q_heads=8,
            num_kv_heads=8,
            head_dim=128,
            is_causal=True,
            dtype=torch.bfloat16,
            rtol=5e-2,
            atol=5e-2,
            check_contiguous=True,
        )

    op_names = {event.name for event in prof.events()}
    assert _BACKEND_TO_ATEN_OP[backend_type] in op_names
