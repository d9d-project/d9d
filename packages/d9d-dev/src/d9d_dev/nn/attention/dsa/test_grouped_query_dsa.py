import pytest
import torch
from d9d.nn.attention import GroupedQueryAttention, GroupedQuerySparseAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from torch.testing import assert_close

_HIDDEN = 64
_HEADS = 8
_HEAD_DIM = 8
_INDEX_HEADS = 4
_INDEX_HEAD_DIM = 16
_BATCH = 2
_SEQ = 16

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_DTYPE = torch.float32


def _position_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(
        rope_base=10000,
        head_dim=_HEAD_DIM,
        max_position_ids=_SEQ,
        device=torch.device(_DEVICE),
        dtype=_DTYPE,
        style=RotaryEmbeddingStyle.HALF,
    )
    return cos.unsqueeze(0).expand(_BATCH, -1, -1), sin.unsqueeze(0).expand(_BATCH, -1, -1)


def _build_dsa(top_k: int, num_key_value_heads: int = _HEADS) -> GroupedQuerySparseAttention:
    torch.manual_seed(42)
    module = GroupedQuerySparseAttention(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        num_key_value_heads=num_key_value_heads,
        head_dim=_HEAD_DIM,
        index_n_heads=_INDEX_HEADS,
        index_head_dim=_INDEX_HEAD_DIM,
        index_top_k=top_k,
        qk_norm_eps=None,
        rope_style=RotaryEmbeddingStyle.HALF,
        sdpa_backend=EagerSdpaBackendConfig(),
    ).to(device=_DEVICE, dtype=_DTYPE)
    module.reset_parameters()
    return module


@pytest.mark.local
@pytest.mark.parametrize("num_key_value_heads", [_HEADS, 2, 1])
def test_output_shape(num_key_value_heads: int) -> None:
    module = _build_dsa(top_k=5, num_key_value_heads=num_key_value_heads)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    out = module(x, attention_mask=None, position_embeddings=_position_embeddings())
    assert out.shape == (_BATCH, _SEQ, _HIDDEN)


@pytest.mark.local
def test_attended_count_never_exceeds_top_k() -> None:
    """Each query attends to at most ``top_k`` causal tokens via the selection mask."""
    top_k = 5
    module = _build_dsa(top_k=top_k)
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
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    out_full = module(x, attention_mask=None, position_embeddings=rope)

    cut = 6
    x_noisy = x.clone()
    x_noisy[:, cut:, :] = torch.randn(_BATCH, _SEQ - cut, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    out_noisy = module(x_noisy, attention_mask=None, position_embeddings=rope)

    assert_close(out_noisy[:, :cut], out_full[:, :cut], rtol=0, atol=1e-5)


@pytest.mark.local
def test_top_k_full_equals_dense_attention() -> None:
    """With ``top_k >= seq_len`` the selection is a no-op and DSA equals dense causal attention."""
    module = _build_dsa(top_k=_SEQ + 4)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    reference = GroupedQueryAttention(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        num_key_value_heads=_HEADS,
        head_dim=_HEAD_DIM,
        qk_norm_eps=None,
        window=AttentionWindow(None, 0),
        rope_style=RotaryEmbeddingStyle.HALF,
        sdpa_backend=EagerSdpaBackendConfig(),
    ).to(device=_DEVICE, dtype=_DTYPE)
    reference.load_state_dict(module.attention.state_dict())

    out_dsa = module(x, attention_mask=None, position_embeddings=rope)
    out_dense = reference(x, attention_mask=None, position_embeddings=rope)
    assert_close(out_dsa, out_dense, rtol=0, atol=1e-5)


@pytest.mark.local
def test_main_loss_trains_attention_but_not_indexer() -> None:
    """The hard top-k selection is non-differentiable, so the main loss trains the attention
    projections (and the input) but leaves the indexer untouched, exactly as DeepSeek-V3.2
    optimizes the indexer separately through its auxiliary objective."""
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE, requires_grad=True)

    out = module(x, attention_mask=None, position_embeddings=_position_embeddings())
    out.mean().backward()

    assert x.grad is not None
    assert module.attention.q_proj.weight.grad is not None
    assert module.indexer.weights_proj.weight.grad is None


@pytest.mark.local
def test_index_scores_are_differentiable() -> None:
    """The indexer is trainable through its (continuous) scores, which the auxiliary
    KL objective uses to align the indexer with the main attention distribution."""
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)

    module.indexer.index_scores(x, None, _position_embeddings()).pow(2).mean().backward()
    assert module.indexer.weights_proj.weight.grad is not None
    assert module.indexer.q_proj.weight.grad is not None


def _padding_mask() -> torch.Tensor:
    """Additive mask hiding the last two key positions, shaped ``(batch, 1, 1, seq_len)``."""
    mask = torch.zeros(_BATCH, 1, 1, _SEQ, device=_DEVICE, dtype=torch.float32)
    mask[..., -2:] = float("-inf")
    return mask


def _reference_indexer_loss(
    module: GroupedQuerySparseAttention,
    x: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Dense reference for the indexer objective: KL(head-averaged attention || indexer softmax)."""
    attn = module.attention
    b, s, _ = x.shape

    positions = torch.arange(s, device=x.device)
    bias = torch.zeros(s, s, device=x.device, dtype=torch.float32).masked_fill_(
        positions.unsqueeze(0) > positions.unsqueeze(1), float("-inf")
    )
    if attention_mask is not None:
        bias = bias + attention_mask

    q, k, _ = attn.project_query_key_value(x, position_embeddings)
    groups = q.shape[2] // k.shape[2]
    q_h = q.transpose(1, 2).float()
    k_h = k.transpose(1, 2).repeat_interleave(groups, dim=1).float()

    probs = torch.softmax((q_h @ k_h.transpose(-1, -2)) * (_HEAD_DIM**-0.5) + bias, dim=-1)
    target = probs.mean(dim=1)

    index_bias = bias.expand(b, 1, s, s).squeeze(1)
    log_probs = torch.log_softmax(module.indexer.index_scores(x, index_bias, position_embeddings), dim=-1)
    per_position = torch.where(target > 0.0, target * (torch.log(target) - log_probs), 0.0).sum(dim=-1)
    return per_position.mean()


@pytest.mark.local
@pytest.mark.parametrize("with_mask", [False, True])
def test_indexer_loss_matches_dense_reference(with_mask: bool) -> None:
    """The chunked, backend-agnostic objective must equal a dense reference KL computation."""
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()
    mask = _padding_mask() if with_mask else None

    actual = module.indexer_loss(x, attention_mask=mask, position_embeddings=rope)
    expected = _reference_indexer_loss(module, x, rope, mask)

    assert actual >= 0.0
    assert_close(actual, expected)


@pytest.mark.local
def test_indexer_loss_target_chunking_is_transparent(monkeypatch) -> None:
    """Query chunking of the KL target must not change the result."""
    from d9d.nn.attention.dsa import loss

    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    unchunked = module.indexer_loss(x, attention_mask=None, position_embeddings=rope)
    monkeypatch.setattr(loss, "_TARGET_PROBABILITY_BUDGET", 1)
    chunked = module.indexer_loss(x, attention_mask=None, position_embeddings=rope)

    assert_close(chunked, unchunked)


@pytest.mark.local
def test_indexer_loss_trains_only_the_indexer() -> None:
    """The auxiliary objective is isolated from the main model: only indexer parameters get gradients."""
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE, requires_grad=True)

    module.indexer_loss(x, attention_mask=None, position_embeddings=_position_embeddings()).backward()

    assert module.indexer.q_proj.weight.grad is not None
    assert module.indexer.k_proj.weight.grad is not None
    assert module.indexer.weights_proj.weight.grad is not None
    assert module.attention.q_proj.weight.grad is None
    assert module.attention.o_proj.weight.grad is None
    assert x.grad is None


@pytest.mark.local
def test_indexer_loss_can_be_optimized() -> None:
    """Optimizing the objective actually aligns the indexer with the attention distribution."""
    module = _build_dsa(top_k=5)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()
    optimizer = torch.optim.Adam(module.indexer.parameters(), lr=1e-2)

    initial = module.indexer_loss(x, attention_mask=None, position_embeddings=rope).item()
    for _ in range(50):
        optimizer.zero_grad()
        loss = module.indexer_loss(x, attention_mask=None, position_embeddings=rope)
        loss.backward()
        optimizer.step()

    assert loss.item() < initial / 2


def _manual_dsa_reference(
    module: GroupedQuerySparseAttention, x: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Independent DSA forward: indexer top-k selection + masked grouped-query attention."""
    attn = module.attention
    b, s, _ = x.shape
    cos, sin = position_embeddings

    positions = torch.arange(s, device=x.device)
    causal = torch.zeros(s, s, device=x.device, dtype=x.dtype).masked_fill_(
        positions.unsqueeze(0) > positions.unsqueeze(1), float("-inf")
    )
    scores = module.indexer.index_scores(x, causal, position_embeddings)
    top_k = min(module.indexer.top_k, s)
    selected = scores.topk(top_k, dim=-1).indices
    selection = torch.full((b, s, s), float("-inf"), device=x.device, dtype=x.dtype).scatter_(-1, selected, 0.0)
    mask = (selection + causal).unsqueeze(1)

    q = attn.q_proj(x).view(b, s, _HEADS, _HEAD_DIM)
    k = attn.k_proj(x).view(b, s, -1, _HEAD_DIM)
    v = attn.v_proj(x).view(b, s, -1, _HEAD_DIM)
    q, k = attn._apply_rope(q, k, cos, sin)

    groups = q.shape[2] // k.shape[2]
    q_h = q.transpose(1, 2)
    k_h = k.transpose(1, 2).repeat_interleave(groups, dim=1)
    v_h = v.transpose(1, 2).repeat_interleave(groups, dim=1)

    logits = (q_h @ k_h.transpose(-1, -2)) * (_HEAD_DIM**-0.5) + mask
    weights = torch.softmax(logits, dim=-1)
    out = (weights @ v_h).transpose(1, 2).reshape(b, s, _HEADS * _HEAD_DIM)
    return attn.o_proj(out)


@pytest.mark.local
@pytest.mark.parametrize("num_key_value_heads", [_HEADS, 2])
def test_matches_independent_masked_attention(num_key_value_heads: int) -> None:
    """The full sparse forward must equal an independent indexer-selection + masked GQA reference."""
    top_k = 5
    module = _build_dsa(top_k=top_k, num_key_value_heads=num_key_value_heads)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    out_module = module(x, attention_mask=None, position_embeddings=rope)
    out_reference = _manual_dsa_reference(module, x, rope)

    # Sanity: the selection is genuinely sparse, not accidentally dense.
    assert top_k < _SEQ
    assert_close(out_module, out_reference, rtol=1e-5, atol=1e-5)


@pytest.mark.local
def test_default_backend_matches_eager() -> None:
    """The default (PyTorch SDPA) backend must agree with the explicit eager backend, confirming
    the folded causal + additive selection mask is handled correctly by a non-causal SDPA call."""
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, dtype=_DTYPE)
    rope = _position_embeddings()

    eager = _build_dsa(top_k=5)
    torch.manual_seed(42)
    default = GroupedQuerySparseAttention(
        hidden_size=_HIDDEN,
        num_attention_heads=_HEADS,
        num_key_value_heads=_HEADS,
        head_dim=_HEAD_DIM,
        index_n_heads=_INDEX_HEADS,
        index_head_dim=_INDEX_HEAD_DIM,
        index_top_k=5,
        qk_norm_eps=None,
        rope_style=RotaryEmbeddingStyle.HALF,
    ).to(device=_DEVICE, dtype=_DTYPE)
    default.load_state_dict(eager.state_dict())

    out_eager = eager(x, attention_mask=None, position_embeddings=rope)
    out_default = default(x, attention_mask=None, position_embeddings=rope)
    assert_close(out_default, out_eager, rtol=1e-4, atol=1e-5)


@pytest.mark.local
@pytest.mark.parametrize("selected_only", [True, False])
def test_padding_and_empty_queries(selected_only):
    module = _build_dsa(top_k=1)
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device=_DEVICE, requires_grad=True)
    rope = _position_embeddings()
    # Row one has exactly one legal key. Before padding participates in ranking, key zero can win.
    with torch.no_grad():
        raw = module.indexer.index_scores(x, None, rope)
    bias = torch.full((_BATCH, 1, _SEQ, _SEQ), -torch.inf, device=x.device)
    bias[:, :, 1, 1] = 0
    bias[:, :, 2:, 1:] = 0
    with torch.no_grad():
        module.indexer.weights_proj.weight.mul_(-1 if raw[0, 1, 0] < raw[0, 1, 1] else 1)
    actual = module(x, rope, attention_mask=bias)
    expected = module.attention(x, rope, attention_mask=bias)
    torch.testing.assert_close(actual[:, 1], expected[:, 1])
    assert actual[:, 0].count_nonzero() == 0
    loss = (
        module(x, rope, attention_mask=bias, return_indexer_loss=True)[1]
        if selected_only
        else module.indexer_loss(x, rope, attention_mask=bias)
    )
    loss.backward()
    if selected_only:
        assert loss.count_nonzero() == 0
    assert x.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.indexer.parameters())


@pytest.mark.local
def test_invalid_head_groups():
    with pytest.raises(ValueError, match="positive multiple"):
        _build_dsa(top_k=4, num_key_value_heads=3)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("budget", [1, 1 << 24])
def test_sparse_training_loss_and_gradients_match_selected_reference(monkeypatch, budget):
    from d9d.nn.attention.dsa import loss
    from d9d.nn.attention.dsa.selection import select_keys

    torch.manual_seed(31)
    module = _build_dsa(top_k=5, num_key_value_heads=2).cuda().bfloat16()
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device="cuda", dtype=torch.bfloat16)
    rope = _position_embeddings()
    bias = torch.randn(_BATCH, _HEADS, _SEQ, _SEQ, device="cuda") * 0.1
    bias[:, :, 0] = -torch.inf
    bias[:, 0] = -torch.inf
    monkeypatch.setattr(loss, "_TARGET_PROBABILITY_BUDGET", budget)
    _, actual = module(x, rope, attention_mask=bias, return_indexer_loss=True)
    params = tuple(module.indexer.parameters())
    upstream = actual.new_tensor(-2.75)
    grads = torch.autograd.grad(actual, params, upstream)

    with torch.no_grad():
        qi, ki, w = module.indexer.project(x, rope)
        ids = select_keys(qi, ki, w, module.indexer.top_k, bias)
        allowed = torch.zeros(_BATCH, _SEQ, _SEQ + 1, device=x.device, dtype=torch.bool)
        allowed.scatter_(-1, ids.long().masked_fill(ids < 0, _SEQ), True)
        allowed = allowed[..., :_SEQ]
        q, k, _ = module.attention.project_query_key_value(x, rope)
        teacher = q.float().transpose(1, 2) @ k.float().repeat_interleave(_HEADS // 2, dim=2).permute(0, 2, 3, 1)
        teacher = (teacher * module.attention.scaling + bias).masked_fill(~allowed[:, None], -torch.inf)
        active = teacher.isfinite().any(dim=-1, keepdim=True)
        target = teacher.masked_fill(~active, 0).softmax(-1).masked_fill(~active, 0).sum(1) / active.sum(1).clamp_min(1)
    scores = (module.indexer.index_scores(x, None, rope) + bias.amax(1)).masked_fill(~allowed, -torch.inf)
    logp = scores.masked_fill(~allowed.any(-1, keepdim=True), 0).log_softmax(-1).masked_fill(target == 0, 0)
    expected = (torch.special.xlogy(target, target) - target * logp).sum(-1).mean()
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
    for grad, ref in zip(grads, torch.autograd.grad(expected, params, upstream), strict=True):
        torch.testing.assert_close(grad.float(), ref.float(), rtol=0.015, atol=2e-5)
        assert (grad.float() - ref.float()).norm() <= 0.006 * ref.float().norm()


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")
@pytest.mark.parametrize("top_k", [3, _SEQ])
def test_autocast_respects_per_head_boolean_mask(top_k):
    from d9d.nn.attention.sdpa.backend import TorchSdpaBackendConfig

    def build(backend):
        return GroupedQuerySparseAttention(
            hidden_size=_HIDDEN,
            num_attention_heads=_HEADS,
            num_key_value_heads=2,
            head_dim=_HEAD_DIM,
            index_n_heads=_INDEX_HEADS,
            index_head_dim=_INDEX_HEAD_DIM,
            index_top_k=top_k,
            qk_norm_eps=None,
            rope_style=RotaryEmbeddingStyle.HALF,
            enable_output_gate=True,
            sdpa_backend=backend,
        ).cuda()

    fast, dense = build(None), build(TorchSdpaBackendConfig())
    dense.load_state_dict(fast.state_dict())
    x = torch.randn(_BATCH, _SEQ, _HIDDEN, device="cuda", requires_grad=True)
    rope = _position_embeddings()
    mask = torch.rand(_BATCH, _HEADS, _SEQ, _SEQ, device="cuda") > 0.3
    mask[:, :, 0] = False
    with torch.autocast("cuda", torch.bfloat16):
        actual, aux = fast(x, rope, attention_mask=mask, return_indexer_loss=True)
        expected = dense(x, rope, attention_mask=mask)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
    assert actual[:, 0].count_nonzero() == 0
    grad = torch.randn_like(actual)
    aux.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in fast.indexer.parameters())
    (dx,) = torch.autograd.grad(actual, x, grad)
    (dx_dense,) = torch.autograd.grad(expected, x, grad)
    torch.testing.assert_close(dx, dx_dense, rtol=0.03, atol=0.006)


@pytest.mark.local
@pytest.mark.parametrize("top_k", [4, _SEQ])
def test_training_reuses_each_microbatch_selection(top_k):
    from torch.profiler import ProfilerActivity, profile

    module = _build_dsa(top_k=top_k).cpu()
    inputs = [torch.randn(_BATCH, _SEQ, _HIDDEN, requires_grad=True) for _ in range(2)]
    rope = tuple(component.cpu() for component in _position_embeddings())
    with profile(activities=[ProfilerActivity.CPU], acc_events=True) as trace:
        first, second = [module(x, rope, return_indexer_loss=True) for x in inputs]
        for output, aux in (second, first):
            (output.square().mean() + aux).backward()
    calls = sum(event.count for event in trace.key_averages() if event.key == "aten::topk")
    assert calls == (2 if top_k < _SEQ else 0)
    for (out, aux), x in zip((first, second), inputs, strict=True):
        torch.testing.assert_close(out, module(x, rope))
        if top_k == _SEQ:
            torch.testing.assert_close(aux, module.indexer_loss(x, rope))
    assert all(x.grad.isfinite().all() for x in inputs)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires native BF16 SDPA.")
@pytest.mark.parametrize("top_k", [3, 9, 16])
def test_packed_training_matches_separate_sequences(top_k):
    from d9d_dev.nn.helper import build_varlen

    layer = (
        GroupedQuerySparseAttention(_HIDDEN, 4, 1, 16, 2, 16, top_k, None, RotaryEmbeddingStyle.HALF).cuda().bfloat16()
    )
    layer.reset_parameters()
    x = torch.randn(1, 16, _HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    phase = torch.randn(1, 16, 16, device=x.device, dtype=x.dtype)
    rope = (phase.cos(), phase.sin())
    bias = torch.arange(16, device=x.device, dtype=torch.float32) * 0.07
    packed = build_varlen([7, 9], x.device)
    out, aux = layer(x, rope, packed, attention_mask=bias, return_indexer_loss=True)
    warm = layer.indexer_loss(x, rope, packed, attention_mask=bias)
    (dx,) = torch.autograd.grad(out[:, 7:].sum(), x)
    assert dx[:, :7].count_nonzero() == 0
    ref_aux, ref_warm = 0, 0
    for start, end in ((0, 7), (7, 16)):
        args = x[:, start:end], tuple(t[:, start:end] for t in rope)
        expected, loss = layer(*args, attention_mask=bias[start:end], return_indexer_loss=True)
        ref_aux += loss * ((end - start) / 16)
        ref_warm += layer.indexer_loss(*args, attention_mask=bias[start:end]) * ((end - start) / 16)
        torch.testing.assert_close(out[:, start:end], expected, rtol=0.02, atol=0.004)
    torch.testing.assert_close((aux, warm), (ref_aux, ref_warm), rtol=0.01, atol=2e-5)


@pytest.mark.local
@pytest.mark.parametrize("selected", [True, False])
def test_bf16_shared_key_gradient_is_independent_of_chunk_size(monkeypatch, selected):
    from d9d.nn.attention.dsa import loss

    seq = 256
    q = torch.ones(1, seq, 1, 16, device=_DEVICE, dtype=torch.bfloat16)
    k = torch.zeros(1, seq, 16, device=_DEVICE, dtype=q.dtype)
    k[:, 0] = 0.5
    k.requires_grad_()
    gates = torch.ones_like(q[..., 0])
    ids = torch.tensor([0, 1], device=_DEVICE).expand(1, seq, 2) if selected else None

    def key_grad():
        objective = loss.projected_indexer_kl_loss((q, k, gates), q, q, 1, None, ids)
        return torch.autograd.grad(objective, k)[0]

    reference = key_grad()
    monkeypatch.setattr(loss, "_TARGET_PROBABILITY_BUDGET", 1)
    torch.testing.assert_close(key_grad(), reference, rtol=0.005, atol=1e-5)


@pytest.mark.local
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8,
    reason="Requires the fused KL kernel on SM80 or later.",
)
@pytest.mark.parametrize("budget", [16, 27])
def test_fused_kl_respects_derivative_budget_with_one_chunk(monkeypatch, budget):
    from d9d.nn.attention.dsa import loss

    q = torch.randn(1, 9, 1, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = q.detach().squeeze(2)
    gates = torch.ones_like(q[..., 0])
    ids = torch.arange(3, device=q.device).expand(1, 9, 3)
    saved = []

    def pack(tensor):
        saved.append((tensor.shape, tensor.dtype))
        return tensor

    monkeypatch.setattr(loss, "_TARGET_PROBABILITY_BUDGET", budget)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        objective = loss.projected_indexer_kl_loss((q, k, gates), q.detach(), k.unsqueeze(2), 1.0, None, ids)
    assert ((ids.shape, torch.float32) in saved) == (ids.numel() <= budget)
    assert torch.autograd.grad(objective, q)[0].isfinite().all()


@pytest.mark.local
def test_broadcast_padding_mask_keeps_a_shared_head():
    from d9d.nn.attention.dsa.selection import expand_attention_bias
    from d9d_kernel.dsa import IndexedKeys

    seq = 128
    mask = torch.ones(1, 1, 1, seq, dtype=torch.bool).expand(1, 32, seq, seq)
    bias = expand_attention_bias(mask, 1, 32, seq)
    assert bias.untyped_storage().nbytes() == seq * torch.float32.itemsize
    ids = torch.arange(seq).view(1, seq, 1)
    assert IndexedKeys(ids, bias).dense_mask(torch.float32).shape == (1, 1, seq, seq)


@pytest.mark.local
def test_gqa_preserves_large_finite_fp32_attention_bias():
    layer = GroupedQueryAttention(
        8, 1, 1, 8, None, AttentionWindow(None, 0), RotaryEmbeddingStyle.HALF, sdpa_backend=EagerSdpaBackendConfig()
    ).to(_DEVICE, torch.float16)
    with torch.no_grad():
        layer.q_proj.weight.zero_()
        layer.k_proj.weight.zero_()
        layer.v_proj.weight.copy_(torch.eye(8))
        layer.o_proj.weight.copy_(torch.eye(8))
    x = torch.eye(8, device=_DEVICE, dtype=torch.float16)[:2].unsqueeze(0)
    rope = (x.new_ones(1, 2, 8), x.new_zeros(1, 2, 8))
    bias = torch.tensor([-80001.0, -80000.0], device=x.device)
    y = layer(x, rope, attention_mask=bias)
    torch.testing.assert_close(y[0, 0], x[0, 0])
    torch.testing.assert_close(y[0, 1, :2], bias.softmax(-1).half())
