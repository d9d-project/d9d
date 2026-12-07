import pytest
import torch
from d9d.nn.attention import MultiHeadLatentAttention, MultiHeadLatentSparseAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from torch.testing import assert_close

_HIDDEN = 64
_HEADS = 8
_QK_NOPE_HEAD_DIM = 8
_QK_ROPE_HEAD_DIM = 8
_V_HEAD_DIM = 8
_KV_LORA_RANK = 16
_INDEX_HEADS = 4
_INDEX_HEAD_DIM = 16
_NORM_EPS = 1e-6
_BATCH = 2
_SEQ = 16

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_DTYPE = torch.float32


def _position_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(
        rope_base=10000,
        head_dim=_QK_ROPE_HEAD_DIM,
        max_position_ids=_SEQ,
        device=torch.device(_DEVICE),
        dtype=_DTYPE,
        style=RotaryEmbeddingStyle.HALF,
    )
    return cos.unsqueeze(0).expand(_BATCH, -1, -1), sin.unsqueeze(0).expand(_BATCH, -1, -1)


def _build_mla_dsa(top_k: int, q_lora_rank: int | None = None) -> MultiHeadLatentSparseAttention:
    torch.manual_seed(42)
    module = MultiHeadLatentSparseAttention(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        kv_lora_rank=_KV_LORA_RANK,
        q_lora_rank=q_lora_rank,
        qk_down_norm_eps=_NORM_EPS,
        index_n_heads=_INDEX_HEADS,
        index_head_dim=_INDEX_HEAD_DIM,
        index_top_k=top_k,
        rope_style=RotaryEmbeddingStyle.HALF,
        sdpa_backend=EagerSdpaBackendConfig(),
    ).to(device=_DEVICE, dtype=_DTYPE)
    module.reset_parameters()
    return module


@pytest.mark.local
@pytest.mark.parametrize("q_lora_rank", [None, 32])
def test_output_shape(q_lora_rank: int | None) -> None:
    module = _build_mla_dsa(top_k=5, q_lora_rank=q_lora_rank)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    out = module(x, attention_mask=None, position_embeddings=_position_embeddings())
    assert out.shape == (_BATCH, _SEQ, _HIDDEN)


@pytest.mark.local
def test_attended_count_never_exceeds_top_k() -> None:
    """Each query attends to at most ``top_k`` causal tokens via the selection mask."""
    top_k = 5
    module = _build_mla_dsa(top_k=top_k)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)

    positions = torch.arange(_SEQ, device=_DEVICE)
    causal_bias = torch.zeros(_SEQ, _SEQ, device=_DEVICE, dtype=_DTYPE).masked_fill_(
        positions.unsqueeze(0) > positions.unsqueeze(1), float("-inf")
    )
    mask = module.indexer(x, causal_bias, _position_embeddings()) + causal_bias
    counts = (mask > float("-inf")).sum(dim=-1)
    assert int(counts.max()) <= top_k


@pytest.mark.local
def test_causal_property() -> None:
    """Outputs at positions < p must not depend on tokens at positions >= p."""
    module = _build_mla_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    out_full = module(x, attention_mask=None, position_embeddings=rope)

    cut = 6
    x_noisy = x.clone()
    x_noisy[:, cut:, :] = torch.randn(_BATCH, _SEQ - cut, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    out_noisy = module(x_noisy, attention_mask=None, position_embeddings=rope)

    assert_close(out_noisy[:, :cut], out_full[:, :cut], rtol=0, atol=1e-5)


@pytest.mark.local
def test_top_k_full_equals_dense_mla() -> None:
    """With ``top_k >= seq_len`` the selection is a no-op and DSA equals dense causal MLA."""
    module = _build_mla_dsa(top_k=_SEQ + 4)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    reference = MultiHeadLatentAttention(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        kv_lora_rank=_KV_LORA_RANK,
        q_lora_rank=None,
        qk_down_norm_eps=_NORM_EPS,
        window=AttentionWindow(None, 0),
        rope_style=RotaryEmbeddingStyle.HALF,
        sdpa_backend=EagerSdpaBackendConfig(),
    ).to(device=_DEVICE, dtype=_DTYPE)
    reference.load_state_dict(module.attention.state_dict())

    out_dsa = module(x, attention_mask=None, position_embeddings=rope)
    out_dense = reference(x, attention_mask=None, position_embeddings=rope)
    assert_close(out_dsa, out_dense, rtol=0, atol=1e-5)


@pytest.mark.local
@pytest.mark.parametrize("q_lora_rank", [None, 32])
def test_matches_independent_masked_mla(q_lora_rank: int | None) -> None:
    """The full sparse forward must equal an independently reconstructed selection mask fed to MLA."""
    top_k = 5
    module = _build_mla_dsa(top_k=top_k, q_lora_rank=q_lora_rank)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    out_module = module(x, attention_mask=None, position_embeddings=rope)

    # Independently rebuild the causal + top-k mask (without build_sparse_selection_mask) and
    # feed it straight to the inner MLA.
    positions = torch.arange(_SEQ, device=_DEVICE)
    causal = torch.zeros(_SEQ, _SEQ, device=_DEVICE, dtype=_DTYPE).masked_fill_(
        positions.unsqueeze(0) > positions.unsqueeze(1), float("-inf")
    )
    selected = module.indexer.select_top_k(x, causal, rope)
    selection = torch.full((_BATCH, _SEQ, _SEQ), float("-inf"), device=_DEVICE, dtype=_DTYPE).scatter_(
        -1, selected, 0.0
    )
    mask = (selection + causal).unsqueeze(1)
    out_reference = module.attention(x, attention_mask=mask, position_embeddings=rope)

    assert top_k < _SEQ
    assert_close(out_module, out_reference, rtol=0, atol=1e-5)


@pytest.mark.local
def test_main_loss_trains_attention_but_not_indexer() -> None:
    """The hard top-k selection is non-differentiable: the main loss trains the MLA projections
    but leaves the indexer untouched, matching DeepSeek-V3.2's separate indexer optimization."""
    module = _build_mla_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE, requires_grad=True)

    out = module(x, attention_mask=None, position_embeddings=_position_embeddings())
    out.mean().backward()

    assert x.grad is not None
    assert module.attention.kv_up_proj.weight.grad is not None
    assert module.indexer.weights_proj.weight.grad is None


@pytest.mark.local
def test_indexer_loss_matches_dense_reference() -> None:
    """The indexer objective must equal a dense KL between the MLA distribution and the indexer."""
    module = _build_mla_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    actual = module.indexer_loss(x, attention_mask=None, position_embeddings=rope)

    positions = torch.arange(_SEQ, device=_DEVICE)
    causal = torch.zeros(_SEQ, _SEQ, device=_DEVICE, dtype=torch.float32).masked_fill_(
        positions.unsqueeze(0) > positions.unsqueeze(1), float("-inf")
    )
    q, k, _ = module.attention.project_query_key_value(x, rope)
    scale = (_QK_NOPE_HEAD_DIM + _QK_ROPE_HEAD_DIM) ** -0.5
    probs = torch.softmax((q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)) * scale + causal, dim=-1)
    target = probs.mean(dim=1)

    log_probs = torch.log_softmax(module.indexer.index_scores(x, causal, rope), dim=-1)
    expected = torch.where(target > 0.0, target * (torch.log(target) - log_probs), 0.0).sum(dim=-1).mean()

    assert actual >= 0.0
    assert_close(actual, expected)


@pytest.mark.local
def test_indexer_loss_trains_only_the_indexer() -> None:
    """The auxiliary objective is isolated from the main model: only indexer parameters get gradients."""
    module = _build_mla_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE, requires_grad=True)

    module.indexer_loss(x, attention_mask=None, position_embeddings=_position_embeddings()).backward()

    assert module.indexer.q_proj.weight.grad is not None
    assert module.indexer.weights_proj.weight.grad is not None
    assert module.attention.kv_up_proj.weight.grad is None
    assert x.grad is None


@pytest.mark.local
def test_projection_hooks_keep_the_rotary_inputs_and_order() -> None:
    layer = _build_mla_dsa(top_k=5).attention
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE)
    calls = []

    def observe_rope(_module, args, outputs):
        query, key, *_ = args
        assert query is key
        calls.append(query.size(2))
        return outputs[0] + key, outputs[1]

    with (
        layer.rope.register_forward_hook(observe_rope),
        layer.kv_down_proj.register_forward_hook(lambda *_: calls.append("down")),
        layer.kv_down_norm.register_forward_hook(lambda *_: calls.append("norm")),
        layer.kv_up_proj.register_forward_hook(lambda *_: calls.append("up")),
    ):
        q, _, _ = layer.project_query_key_value(x, _position_embeddings())
    normal, _, _ = layer.project_query_key_value(x, _position_embeddings())
    assert calls == [_HEADS, "down", "norm", "up", 1]
    raw = layer.q_proj(x).unflatten(-1, (_HEADS, _QK_NOPE_HEAD_DIM + _QK_ROPE_HEAD_DIM))
    assert_close(q[..., _QK_NOPE_HEAD_DIM:], normal[..., _QK_NOPE_HEAD_DIM:] + raw[..., _QK_NOPE_HEAD_DIM:])


def _hopper_latent_inputs(dtype: torch.dtype):
    from d9d_kernel.dsa import IndexedKeys

    torch.manual_seed(18)
    seq, dim = 16384, 64
    layer = MultiHeadLatentAttention(
        dim, 16, 128, 64, 128, 512, None, 1e-6, AttentionWindow(None, 0), RotaryEmbeddingStyle.HALF
    ).to(device="cuda", dtype=dtype)
    layer.reset_parameters()
    x = torch.randn(1, seq, dim, device="cuda", dtype=dtype, requires_grad=True)
    rope = tuple(
        t.unsqueeze(0) for t in prepare_rotary_cos_sin_emb(10000, 64, seq, x.device, x.dtype, RotaryEmbeddingStyle.HALF)
    )
    positions = torch.arange(seq, device=x.device, dtype=torch.int32)
    ids = positions[:, None] - torch.arange(2048, device=x.device, dtype=positions.dtype)
    return layer, x, rope, IndexedKeys(ids.clamp_min_(-1).unsqueeze(0), None)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_latent_selection_preserves_projected_states_and_gradients() -> None:
    layer, x, rope, mask = _hopper_latent_inputs(torch.bfloat16)
    inputs = (x, *layer.parameters())

    def run() -> tuple[torch.Tensor, ...]:
        out, q, k = layer(x, rope, attention_mask=mask, return_query_key=True)
        loss = out.float().square().mean() + q.float().square().mean() + k.float().square().mean()
        return out.detach(), q.detach(), k.detach(), *torch.autograd.grad(loss, inputs)

    actual = run()
    # A hook on the KV expansion must still see and be able to replace its projected activations.
    seen = []

    def observe(_module, _args, value):
        seen.append(value.shape)

    with layer.kv_up_proj.register_forward_hook(observe):
        reference = run()
    assert seen == [(1, x.size(1), 16 * 256)]
    for got, want in zip(actual, reference, strict=True):
        error = torch.linalg.vector_norm(got.float() - want.float()) / torch.linalg.vector_norm(want.float()).clamp_min(
            1e-20
        )
        assert error < 0.012


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_latent_selection_autocasts_fp32_normalized_latents() -> None:
    layer, x, rope, mask = _hopper_latent_inputs(torch.float32)
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
        layer.kv_down_norm.register_forward_hook(lambda _module, _args, latent: latent.float()),
    ):
        actual = layer(x, rope, attention_mask=mask)
        with layer.kv_up_proj.register_forward_hook(lambda *_: None):
            reference = layer(x, rope, attention_mask=mask)
    assert actual.dtype == torch.bfloat16
    assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_latent_selection_empty_rows_with_nonfinite_value_weights() -> None:
    layer, x, rope, mask = _hopper_latent_inputs(torch.bfloat16)
    with torch.no_grad():
        layer.kv_up_proj.weight[128, 0] = torch.nan
        mask.indices[0, 0] = 1  # Only future keys.
        mask.indices[0, 1] = -1
        output = layer(x, rope, attention_mask=mask)
    assert_close(output[:, :2], torch.zeros_like(output[:, :2]), rtol=0, atol=0)
    assert output[:, 2].isnan().all()
