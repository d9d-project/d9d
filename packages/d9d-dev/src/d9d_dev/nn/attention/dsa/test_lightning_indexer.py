import pytest
import torch
from d9d.nn.attention import LightningIndexer
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from torch.testing import assert_close

_HIDDEN = 32
_INDEX_HEADS = 3
_INDEX_HEAD_DIM = 8
_BATCH = 2
_SEQ = 12


def _causal_bias(seq_len: int) -> torch.Tensor:
    positions = torch.arange(seq_len)
    disallowed = positions.unsqueeze(0) > positions.unsqueeze(1)
    return torch.zeros(seq_len, seq_len).masked_fill_(disallowed, float("-inf"))


def _position_embeddings(rope_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(
        rope_base=10000,
        head_dim=rope_dim,
        max_position_ids=_SEQ,
        device=torch.device("cpu"),
        dtype=torch.float32,
        style=RotaryEmbeddingStyle.HALF,
    )
    return cos.unsqueeze(0).expand(_BATCH, -1, -1), sin.unsqueeze(0).expand(_BATCH, -1, -1)


def _build_indexer(top_k: int, rope_dim: int | None = None) -> LightningIndexer:
    torch.manual_seed(42)
    indexer = LightningIndexer(
        hidden_size=_HIDDEN,
        num_heads=_INDEX_HEADS,
        head_dim=_INDEX_HEAD_DIM,
        top_k=top_k,
        rope_style=RotaryEmbeddingStyle.HALF,
        rope_dim=rope_dim,
    )
    indexer.reset_parameters()
    return indexer


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _rope(x: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Independent HALF-style RoPE for tensors shaped ``(batch, seq_len, heads, dim)``."""
    cos, sin = position_embeddings
    return x * cos.unsqueeze(2) + _rotate_half(x) * sin.unsqueeze(2)


def _reference_index_scores(
    indexer: LightningIndexer,
    x: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    rope_dim: int,
) -> torch.Tensor:
    """Eq. 1 of the DeepSeek-V3.2 report, with RoPE on the leading ``rope_dim`` components."""
    q = indexer.q_proj(x).view(_BATCH, _SEQ, _INDEX_HEADS, _INDEX_HEAD_DIM)
    k = indexer.k_proj(x).unsqueeze(2)

    q_rope, q_nope = q.split([rope_dim, _INDEX_HEAD_DIM - rope_dim], dim=-1)
    k_rope, k_nope = k.split([rope_dim, _INDEX_HEAD_DIM - rope_dim], dim=-1)
    q = torch.cat([_rope(q_rope, position_embeddings), q_nope], dim=-1)
    k = torch.cat([_rope(k_rope, position_embeddings), k_nope], dim=-1).squeeze(2)

    weights = indexer.weights_proj(x) * (_INDEX_HEADS**-0.5)
    per_head = torch.relu(torch.einsum("bqhd,bkd->bqhk", q, k) * (_INDEX_HEAD_DIM**-0.5))
    return torch.einsum("bqh,bqhk->bqk", weights, per_head)


@pytest.mark.local
@pytest.mark.parametrize("rope_dim", [None, 4])
def test_index_scores_match_equation(rope_dim: int | None) -> None:
    """index_scores must equal the gated ReLU dot-product of Eq. 1 over RoPE-rotated q/k."""
    indexer = _build_indexer(top_k=4, rope_dim=rope_dim)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    effective_rope_dim = rope_dim if rope_dim is not None else _INDEX_HEAD_DIM
    rope = _position_embeddings(effective_rope_dim)

    actual = indexer.index_scores(x, None, rope)
    expected = _reference_index_scores(indexer, x, rope, effective_rope_dim)

    assert_close(actual, expected)


@pytest.mark.local
def test_index_scores_depend_on_position() -> None:
    """RoPE makes the scores position-aware: identical tokens at different offsets score differently."""
    indexer = _build_indexer(top_k=4)
    rope = _position_embeddings(_INDEX_HEAD_DIM)

    x = torch.randn(_BATCH, 1, _HIDDEN).expand(_BATCH, _SEQ, _HIDDEN).contiguous()
    scores = indexer.index_scores(x, None, rope)

    # Every query sees the very same token at every position, so without RoPE each row would be constant.
    assert not torch.allclose(scores[:, -1, 0], scores[:, -1, -1])


@pytest.mark.local
def test_rope_dim_exceeding_head_dim_is_rejected() -> None:
    with pytest.raises(ValueError, match="rope_dim"):
        LightningIndexer(
            hidden_size=_HIDDEN,
            num_heads=_INDEX_HEADS,
            head_dim=_INDEX_HEAD_DIM,
            top_k=4,
            rope_style=RotaryEmbeddingStyle.HALF,
            rope_dim=_INDEX_HEAD_DIM + 2,
        )


@pytest.mark.local
def test_selection_mask_matches_top_k_indices(monkeypatch) -> None:
    """The additive mask is zero exactly at the selected indices and -inf elsewhere."""
    from d9d.nn.attention.dsa import selection

    monkeypatch.setattr(selection, "_SCORE_BUDGET", 1)
    top_k = 4
    indexer = _build_indexer(top_k=top_k)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    bias = _causal_bias(_SEQ)
    rope = _position_embeddings(_INDEX_HEAD_DIM)

    indices = indexer.select_top_k(x, bias, rope)
    assert_close(indexer.select_top_k(x, None, rope), indexer.index_scores(x, None, rope).topk(top_k).indices)
    mask = indexer(x, bias, rope)

    assert indices.shape == (_BATCH, _SEQ, min(top_k, _SEQ))
    rebuilt = torch.full((_BATCH, _SEQ, _SEQ), float("-inf")).scatter_(-1, indices, 0.0)
    assert_close(mask, rebuilt.masked_fill(bias.isneginf(), -torch.inf))


@pytest.mark.local
def test_boolean_packing_mask_matches_additive_mask():
    indexer = _build_indexer(top_k=3)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    rope = _position_embeddings(_INDEX_HEAD_DIM)
    document = torch.arange(_SEQ) // 4
    allowed = (document == document[:, None]).tril()
    allowed[0] = False
    bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(~allowed, -torch.inf)
    assert_close(indexer.index_scores(x, allowed, rope), indexer.index_scores(x, bias, rope))
    mask = indexer(x, allowed, rope)
    assert_close(mask, indexer(x, bias, rope))
    assert mask[:, 0].isneginf().all()


@pytest.mark.local
def test_causal_bias_excludes_future() -> None:
    """With a causal bias, no future token is ever selected and every query keeps at least one."""
    indexer = _build_indexer(top_k=3)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    bias = _causal_bias(_SEQ)

    mask = indexer(x, bias, _position_embeddings(_INDEX_HEAD_DIM)) + bias
    allowed = mask > float("-inf")

    future = torch.triu(torch.ones(_SEQ, _SEQ, dtype=torch.bool), diagonal=1)
    assert not (allowed & future).any()
    assert (allowed.sum(dim=-1) >= 1).all()


@pytest.mark.local
@pytest.mark.parametrize("top_k", [1, 4, _SEQ + 8])
def test_attended_count_never_exceeds_top_k(top_k: int) -> None:
    """Each query attends to at most ``top_k`` (and at most the causal context) tokens."""
    indexer = _build_indexer(top_k=top_k)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN)
    bias = _causal_bias(_SEQ)

    mask = indexer(x, bias, _position_embeddings(_INDEX_HEAD_DIM)) + bias
    counts = (mask > float("-inf")).sum(dim=-1)

    causal_context = torch.arange(1, _SEQ + 1)
    assert (counts <= min(top_k, _SEQ)).all()
    assert (counts <= causal_context).all()


@pytest.mark.local
def test_index_scores_are_float32() -> None:
    """Scores are accumulated in float32 even for low-precision inputs to stabilise top-k."""
    indexer = _build_indexer(top_k=4).to(torch.bfloat16)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, dtype=torch.bfloat16)
    rope = _position_embeddings(_INDEX_HEAD_DIM)
    assert all(t.dtype == torch.bfloat16 for t in indexer.project(x, rope))
    scores = indexer.index_scores(x, None, rope)
    assert scores.dtype == torch.float32


@pytest.mark.local
@pytest.mark.parametrize("top_k", [0, -1])
def test_top_k_must_be_positive(top_k):
    with pytest.raises(ValueError, match="top_k"):
        _build_indexer(top_k)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_tiled_index_scores_match_fp32_reference(dtype):
    from d9d_kernels.dsa.scores import causal_index_scores

    batch, seq, heads, dim = 2, 157, 5, 24
    q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=dtype)
    k = torch.randn(batch, seq, dim, device="cuda", dtype=dtype)
    w = torch.randn(batch, seq, heads, device="cuda", dtype=dtype)
    start, count = 27, 85
    scores = causal_index_scores(q, k, w, start, count)
    prefix = causal_index_scores(q, k, w, start, count, key_count=start + count)
    dots = torch.einsum("bqhd,bsd->bqhs", q[:, start : start + count].float(), k.float())
    ref = torch.einsum("bqh,bqhs->bqs", w[:, start : start + count].float(), (dots * dim**-0.5).relu())
    pos = torch.arange(seq, device=q.device)
    ref.masked_fill_(pos > pos[start : start + count, None], -torch.inf)
    torch.testing.assert_close(scores, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(prefix, ref[..., : start + count], rtol=1e-4, atol=1e-4)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_causal_topk_across_query_chunks(monkeypatch):
    from d9d.nn.attention.dsa import selection

    seq, count, boundary = 2072, 2048, 2065
    monkeypatch.setattr(selection, "_SCORE_BUDGET", seq * 32)
    pos = torch.arange(seq, device="cuda", dtype=torch.int32)
    # Split the position across two BF16 components so every key has a distinct score.
    k = torch.stack((pos // 64, pos % 64), dim=-1).to(torch.bfloat16).unsqueeze(0)
    q = k.new_tensor([64, 1]).expand(1, seq, 1, 2)
    segments = (pos >= boundary).int()
    ids = selection.select_keys(q, k, torch.ones_like(q[..., 0]), count, None, segments=segments)
    expected = pos[:, None] - torch.arange(count - 1, -1, -1, device=pos.device, dtype=pos.dtype)
    expected.masked_fill_(expected < (segments * boundary)[:, None], -1)
    assert_close(ids[0].sort().values, expected)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
def test_causal_topk_empty_batch():
    from d9d.nn.attention.dsa.selection import select_keys

    q = torch.empty(0, 65536, 8, 64, device="cuda", dtype=torch.bfloat16)
    indices = select_keys(q, q[:, :, 0], q[..., 0], 2048, None)
    assert indices.shape == (0, 65536, 2048)
    assert indices.dtype == torch.int32
