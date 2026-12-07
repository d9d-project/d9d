import pytest
import torch
from d9d.nn.attention import GroupedQueryAttention, VarlenMetadata
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from torch.testing import assert_close


@pytest.mark.local
@pytest.mark.parametrize("window", [None, 2])
def test_shared_kv_matches_dense_cross_layer_attention(window: int | None) -> None:
    torch.manual_seed(7)

    def layer(shared: bool) -> GroupedQueryAttention:
        obj = GroupedQueryAttention(
            24,
            4,
            2,
            8,
            1e-6,
            AttentionWindow(window, 0),
            RotaryEmbeddingStyle.HALF,
            rope_dim=4,
            sdpa_backend=EagerSdpaBackendConfig(),
            reuse_kv=shared,
        )
        obj.reset_parameters()
        return obj

    src, dst = layer(False), layer(True)
    x = torch.randn(1, 13, 24, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    angles = torch.randn(1, 13, 2).repeat(1, 1, 2)
    rope = angles.cos(), angles.sin()
    packed = VarlenMetadata(torch.tensor([0, 5, 13], dtype=torch.int32), 8)
    first, kv = src(x, rope, packed, return_kv=True)
    out = dst(y, rope, packed, shared_kv=kv)
    assert dst.k_proj is dst.v_proj is dst.k_norm is None
    with pytest.raises(ValueError, match="requires shared_kv"):
        dst(y, rope)
    # Obtain the consumer queries from an ordinary GQA with identical query weights.
    ref = layer(False)
    ref.load_state_dict(dst.state_dict(), strict=False)
    q = ref.project_query_key_value(y, rope)[0]
    _, k, v = src.project_query_key_value(x, rope)
    pos = torch.arange(13)
    allowed = (pos <= pos[:, None]) & ((pos < 5) == (pos[:, None] < 5))
    if window is not None:
        allowed &= pos >= pos[:, None] - window
    dense = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed, enable_gqa=True
        )
        .transpose(1, 2)
        .reshape(1, 13, -1)
    )
    expected = dst.o_proj(dense)
    assert_close(out, expected)
    w = torch.randn_like(out)
    params = (x, y, src.k_proj.weight, src.v_proj.weight, src.k_norm.weight, dst.o_proj.weight)
    actual = torch.autograd.grad(((first + out) * w).sum(), params, retain_graph=True)
    reference = torch.autograd.grad(((first + expected) * w).sum(), params)
    for a, b in zip(actual, reference, strict=True):
        assert_close(a, b, rtol=1e-4, atol=2e-6)


@pytest.mark.local
@pytest.mark.parametrize("rope_dim", [None, 4])
def test_gqa_applies_rotary_module_hook(rope_dim: int | None) -> None:
    layer = GroupedQueryAttention(
        32,
        4,
        2,
        8,
        None,
        AttentionWindow(None, 0),
        RotaryEmbeddingStyle.HALF,
        rope_dim=rope_dim,
        sdpa_backend=EagerSdpaBackendConfig(),
    )
    x = torch.randn(1, 5, 32)
    width = rope_dim or 8
    cos = torch.ones(1, 5, width)
    sin = torch.zeros_like(cos)
    calls = []

    def replace_rotary(_module, _args, outputs):
        q, k = outputs
        calls.append((q.size(2), k.size(2)))
        return torch.zeros_like(q), torch.zeros_like(k)

    with layer.rope.register_forward_hook(replace_rotary):
        q, k, _ = layer.project_query_key_value(x, (cos, sin))
    assert calls == [(4, 2)]
    assert q[..., :width].count_nonzero() == 0
    assert k[..., :width].count_nonzero() == 0
