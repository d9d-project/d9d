import pytest
import torch
from d9d.nn.attention import MultiHeadLatentAttention, MultiHeadLatentSparseAttention
from d9d.nn.attention.sdpa import EagerSdpaBackendConfig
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
        is_causal=True,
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
