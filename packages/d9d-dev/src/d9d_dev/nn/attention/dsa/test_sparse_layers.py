import copy
from dataclasses import dataclass, replace

import pytest
import torch
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel_dev.compare import ROW_RTOL, assert_rows_close
from torch.testing import assert_close

from d9d_dev.nn.attention.dsa import reference_impl as ref
from d9d_dev.nn.helper import build_varlen, grad_tolerance_for, kl_tolerance_for
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.tolerances import GradTolerance

_HIDDEN = 64


@dataclass(frozen=True)
class _Setup:
    """The configuration of a sparse layer and the length of its input rows."""

    kind: str
    top_k: int
    seq: int
    heads: int = 8
    head_dim: int = 32
    rope: int = 16
    index_heads: int = 4
    index_dim: int = 32
    # MLA: nope, value and latent widths, and the rank of the Q low-rank path.
    latent: tuple[int, int, int, int | None] = (32, 24, 48, None)
    reuse_indices: bool = False
    absorb: bool = False

    def build(
        self, backend: EagerSdpaBackendConfig | None
    ) -> GroupedQuerySparseAttention | MultiHeadLatentSparseAttention:
        index = {"index_n_heads": self.index_heads, "index_head_dim": self.index_dim, "index_top_k": self.top_k}
        if self.kind in {"gqa", "mqa"}:
            return GroupedQuerySparseAttention(
                hidden_size=_HIDDEN,
                num_attention_heads=self.heads,
                num_key_value_heads=2 if self.kind == "gqa" else 1,
                head_dim=self.head_dim,
                qk_norm_eps=1e-6,
                rope_style=RotaryEmbeddingStyle.HALF,
                rope_dim=self.rope,
                enable_output_gate=self.kind == "gqa",
                sdpa_backend=backend,
                **index,
            )
        nope, value, rank, q_lora = self.latent
        return MultiHeadLatentSparseAttention(
            hidden_size=_HIDDEN,
            num_attention_heads=self.heads,
            qk_nope_head_dim=nope,
            qk_rope_head_dim=self.rope,
            v_head_dim=value,
            kv_lora_rank=rank,
            q_lora_rank=q_lora,
            qk_down_norm_eps=1e-6,
            rope_style=RotaryEmbeddingStyle.HALF,
            sdpa_backend=backend,
            reuse_indices=self.reuse_indices,
            absorb_kv_projection=self.absorb,
            **index,
        )


_SETUPS = {
    "gqa": _Setup("gqa", 5, 37),
    "mqa": _Setup("mqa", 5, 37),
    "mla": _Setup("mla", 5, 37),
    "mla-q-lora": _Setup("mla", 5, 37, latent=(32, 24, 48, 32)),
    # The widths of DeepSeek-V3, without weight absorption (see test_absorbed_latent_attention_long_rows).
    "mla-deepseek": _Setup("mla", 5, 37, heads=16, rope=64, index_dim=64, latent=(128, 128, 512, 64)),
}
# The layer in bf16 on CUDA runs the indexed kernel, and in fp32 on CPU the dense masked path of the eager backend.
_MODES = {
    "cuda-bf16": ("cuda", torch.bfloat16, False),
    "cuda-autocast": ("cuda", torch.float32, True),
    "cpu-fp32": ("cpu", torch.float32, False),
}
_MASKS = ["none", "padding", "per-head", "packed"]
_CASES = [
    pytest.param(setup, *mode, mask, id=f"{name}-{mode_name}-{mask}")
    for name, setup in _SETUPS.items()
    for mode_name, mode in _MODES.items()
    for mask in _MASKS
]
# 2048 keys of 128-dimensional heads in groups of four: H100 computes the KL from the attention kernel's logits.
# Both packed documents are longer than 2048 tokens, so every query of their tails selects 2048 keys. The length is
# not a multiple of eight, which keeps the selection off the dense SDPA path of H100.
_LONG = _Setup("gqa", 2048, 4153, head_dim=128, index_heads=8, index_dim=64)
_LONG_CASES = [
    pytest.param(_LONG, *_MODES[mode_name], mask, id=f"gqa-2048-keys-{mode_name}-{mask}")
    for mode_name in ("cuda-bf16", "cuda-autocast")
    for mask in ("none", "packed")
]


def _inputs(setup: _Setup, mask: str, device: str, dtype: torch.dtype):
    # Rows of more than 8192 tokens stay alone to bound the dense reference.
    batch = 1 if mask == "packed" or setup.seq > 8192 else 2
    x = torch.randn(batch, setup.seq, _HIDDEN, device=device, dtype=dtype)
    style = RotaryEmbeddingStyle.HALF
    cos, sin = prepare_rotary_cos_sin_emb(10000, setup.rope, setup.seq, torch.device(device), dtype, style)
    rope = (cos.expand(batch, -1, -1), sin.expand(batch, -1, -1))
    varlen, segments, keep = None, None, None
    match mask:
        case "padding":
            # The first tokens of the second row are padding, invisible as keys.
            keep = torch.ones(batch, 1, 1, setup.seq, device=device, dtype=torch.bool)
            keep[1, ..., :6] = False
        case "per-head":
            keep = torch.rand(batch, setup.heads, setup.seq, setup.seq, device=device) > 0.3
            keep[:, :, :, 0] = True
        case "packed":
            lengths = [setup.seq // 2, setup.seq - setup.seq // 2]
            varlen = build_varlen(lengths, device)
            segments = varlen.segment_ids(setup.seq)
    bias = None if keep is None else torch.zeros(keep.shape, device=device).masked_fill(~keep, -torch.inf)
    if bias is not None:
        bias = bias.expand(batch, -1, setup.seq, setup.seq)
    return x, rope, varlen, segments, keep, bias


def _indexer_tolerance(precision: torch.dtype) -> GradTolerance:
    """Returns the tolerance of the indexer gradients of the KL."""
    if precision == torch.float32:
        return grad_tolerance_for(torch.float32)
    # A bf16 indexer rounds its projections, so a few index dots near zero land on the other side of the ReLU (7 of
    # 11k in the DeepSeek case). Their terms drop out of the KL gradient or join it, which turns the gradient by up to
    # about 0.013.
    return replace(grad_tolerance_for(torch.bfloat16), tol_angle=0.03)


def _assert_top_k(keys: torch.Tensor, scores: torch.Tensor, top_k: int, precision: torch.dtype) -> None:
    """Checks that the selected ``keys`` of each query score like its top-k allowed keys.

    ``scores`` are the reference indexer scores with minus infinity for keys that are not allowed.
    """
    count = min(top_k, scores.size(-1))
    picked = scores.masked_fill(~keys, -torch.inf).topk(count).values
    best = scores.topk(count).values
    # Rounding of the low-precision indexer moves a score by a few percent of the largest score of its row. It may
    # swap keys with nearly equal scores at the cutoff, never distant ones.
    scale = best.masked_fill(best.isneginf(), 0).abs().amax(-1, keepdim=True).clamp_min(1e-12)
    assert_close(picked / scale, best / scale, rtol=0, atol=1e-4 if precision == torch.float32 else 5e-2)


@pytest.mark.local
@pytest.mark.parametrize(("setup", "device", "dtype", "autocast", "mask"), _CASES + _LONG_CASES)
def test_sparse_attention_and_indexer_loss(setup: _Setup, device, dtype, autocast, mask):
    torch_device = torch.device(device)
    layer = setup.build(EagerSdpaBackendConfig() if device == "cpu" else None).to(torch_device, dtype)
    layer.reset_parameters()
    reference = copy.deepcopy(layer).float()
    x, rope, varlen, segments, keep, bias = _inputs(setup, mask, device, dtype)
    x.requires_grad_()

    precision = torch.bfloat16 if autocast else dtype
    with torch.autocast(device, torch.bfloat16, enabled=autocast):
        (out, kl), routing = layer(x, rope, varlen, attention_mask=keep, return_indexer_loss=True, return_routing=True)
        plain = layer(x, rope, varlen, attention_mask=keep)
    # Requesting the indexer loss may only change the rounding of the output.
    assert_rows_close(out, plain, ROW_RTOL[precision], row_dims=1)

    x_ref = x.detach().float().requires_grad_()
    rope_ref = tuple(t.float() for t in rope)
    allowed = ref.allowed_keys(setup.seq, torch_device, segments, bias)
    history = setup.seq if varlen is None else varlen.max_seqlen
    if setup.top_k < history:
        # The layer selects the top-k keys among the allowed ones, by the indexer scores of Eq. 1.
        indices = routing.indices
        assert indices is not None
        assert indices.shape == (x.size(0), setup.seq, min(setup.top_k, setup.seq))
        keys = ref.selection_mask(indices, setup.seq)
        assert not (keys & ~allowed).any(), "Selected a key that is masked, in the future or in another document."
        assert torch.equal(keys.sum(-1), allowed.expand_as(keys).sum(-1).clamp_max(setup.top_k)), "Too few keys"
        with torch.no_grad():
            scores = ref.index_scores(reference, x_ref, rope_ref, setup.index_heads, setup.index_dim)
            if bias is not None:
                scores = scores + bias.amax(1)
        _assert_top_k(keys, scores.masked_fill(~allowed, -torch.inf), setup.top_k, precision)
    else:
        keys = allowed.expand(x.size(0), -1, -1)

    expected = ref.sparse_attention(reference, x_ref, rope_ref, keys, bias)
    logits, _ = ref.attention_logits(reference, x_ref, rope_ref, bias)
    scores = ref.index_scores(reference, x_ref, rope_ref, setup.index_heads, setup.index_dim)
    expected_kl = ref.indexer_kl(scores, logits, keys, bias)
    assert_rows_close(out.float(), expected, ROW_RTOL[precision], row_dims=1)
    kl_tolerance = kl_tolerance_for(precision)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)

    tolerance = grad_tolerance_for(precision)
    # The hard top-k is not differentiable: the main loss trains the attention, the KL trains the indexer alone.
    grad = torch.randn_like(out)
    main = (out.float() * grad).sum()
    main_ref = (expected * grad.float()).sum()
    attention_params = list(layer.attention.parameters())
    actual = torch.autograd.grad(main, [x, *attention_params], retain_graph=True)
    wanted = torch.autograd.grad(main_ref, [x_ref, *reference.attention.parameters()], retain_graph=True)
    for name, got, want in zip(["x", *(n for n, _ in layer.attention.named_parameters())], actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, tolerance, name=name)
    indexer_grads = torch.autograd.grad(main, list(layer.indexer.parameters()), allow_unused=True, retain_graph=True)
    assert all(g is None for g in indexer_grads)

    actual = torch.autograd.grad(kl, list(layer.indexer.parameters()), retain_graph=True)
    wanted = torch.autograd.grad(expected_kl, list(reference.indexer.parameters()))
    for name, got, want in zip((n for n, _ in layer.indexer.named_parameters()), actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, _indexer_tolerance(precision), name=name)
    assert all(g is None for g in torch.autograd.grad(kl, [x, *attention_params], allow_unused=True))


@pytest.mark.local
@pytest.mark.parametrize(("setup", "device", "dtype", "autocast", "mask"), _CASES)
def test_indexer_warmup(setup: _Setup, device, dtype, autocast, mask):
    torch_device = torch.device(device)
    layer = setup.build(EagerSdpaBackendConfig() if device == "cpu" else None).to(torch_device, dtype)
    layer.reset_parameters()
    reference = copy.deepcopy(layer).float()
    x, rope, varlen, segments, keep, bias = _inputs(setup, mask, device, dtype)

    precision = torch.bfloat16 if autocast else dtype
    with torch.autocast(device, torch.bfloat16, enabled=autocast):
        kl = layer.indexer_loss(x, rope, varlen, attention_mask=keep)

    # Dense warm-up distills the attention over every allowed key.
    x_ref, rope_ref = x.float(), tuple(t.float() for t in rope)
    keys = ref.allowed_keys(setup.seq, torch_device, segments, bias).expand(x.size(0), -1, -1)
    logits, _ = ref.attention_logits(reference, x_ref, rope_ref, bias)
    scores = ref.index_scores(reference, x_ref, rope_ref, setup.index_heads, setup.index_dim)
    expected = ref.indexer_kl(scores, logits, keys, bias)
    kl_tolerance = kl_tolerance_for(precision)
    assert_close(kl, expected, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    actual = torch.autograd.grad(kl, list(layer.indexer.parameters()), retain_graph=True)
    wanted = torch.autograd.grad(expected, list(reference.indexer.parameters()))
    for name, got, want in zip((n for n, _ in layer.indexer.named_parameters()), actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, _indexer_tolerance(precision), name=name)
    assert all(g is None for g in torch.autograd.grad(kl, list(layer.attention.parameters()), allow_unused=True))


@pytest.mark.local
def test_absorbed_latent_attention_long_rows():
    # DeepSeek widths, 2048 keys and 16384 tokens: on H100 the absorbed layer attends to the shared latent with the
    # key projection folded into each query. The reference expands the latent with the same weights.
    if torch.cuda.mem_get_info()[0] < 24 * 2**30:
        pytest.skip("Requires 24 GiB of free GPU memory.")
    setup = _Setup(
        "mla", 2048, (1 << 14) + 37, heads=16, rope=64, index_dim=64, latent=(128, 128, 512, 64), absorb=True
    )
    device = torch.device("cuda")
    layer = setup.build(None).to(device, torch.bfloat16)
    layer.reset_parameters()
    reference = copy.deepcopy(layer).float()
    x, rope, *_ = _inputs(setup, "none", "cuda", torch.bfloat16)
    x.requires_grad_()

    (out, kl), routing = layer(x, rope, return_indexer_loss=True, return_routing=True)

    x_ref = x.detach().float().requires_grad_()
    rope_ref = tuple(t.float() for t in rope)
    # A sample of rows, with the first queries that see fewer than 2048 keys.
    edges = [0, 1, 2, 2046, 2047, 2048, 8191, 16383, setup.seq - 1]
    rows = torch.cat((torch.tensor(edges), torch.randperm(setup.seq)[:23])).unique().to(device)
    keys = ref.selection_mask(routing.indices[:, rows], setup.seq)
    allowed = ref.allowed_keys(setup.seq, device, None, None, rows)
    assert not (keys & ~allowed).any(), "Selected a key in the future."
    assert torch.equal(keys.sum(-1), allowed.sum(-1).clamp_max(setup.top_k)), "Too few keys"
    with torch.no_grad():
        scores = ref.index_scores(reference, x_ref, rope_ref, setup.index_heads, setup.index_dim, rows)
    _assert_top_k(keys, scores.masked_fill(~allowed, -torch.inf), setup.top_k, torch.bfloat16)

    expected = ref.sparse_attention(reference, x_ref, rope_ref, keys, None, rows)
    assert_rows_close(out[:, rows].float(), expected, ROW_RTOL[torch.bfloat16], row_dims=1)
    grad = torch.zeros_like(out)
    grad[:, rows] = torch.randn_like(grad[:, rows])
    params = list(layer.attention.parameters())
    actual = torch.autograd.grad((out.float() * grad).sum(), [x, *params], retain_graph=True)
    wanted = torch.autograd.grad((expected * grad[:, rows].float()).sum(), [x_ref, *reference.attention.parameters()])
    tolerance = grad_tolerance_for(torch.bfloat16)
    for name, got, want in zip(["x", *(n for n, _ in layer.attention.named_parameters())], actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, tolerance, name=name)

    # The KL of all rows, chunk by chunk: the dense logits of all rows do not fit in memory.
    expected_kl = torch.zeros((), device=device)
    with torch.no_grad():
        for chunk in torch.arange(setup.seq, device=device).split(2048):
            chunk_keys = ref.selection_mask(routing.indices[:, chunk], setup.seq)
            logits, _ = ref.attention_logits(reference, x_ref, rope_ref, None, chunk)
            chunk_scores = ref.index_scores(reference, x_ref, rope_ref, setup.index_heads, 64, chunk)
            expected_kl += ref.indexer_kl(chunk_scores, logits, chunk_keys, None) * len(chunk) / setup.seq
    kl_tolerance = kl_tolerance_for(torch.bfloat16)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)

    # Without absorption the layer expands the latent through kv_up_proj, where a forward hook sees it.
    expanded = replace(setup, absorb=False).build(None).to(device, torch.bfloat16)
    expanded.load_state_dict(layer.state_dict())
    seen = []
    with torch.no_grad(), expanded.attention.kv_up_proj.register_forward_hook(lambda *args: seen.append(args[2].shape)):
        plain = expanded(x, rope)
    assert seen == [(1, setup.seq, 16 * 256)]
    assert_rows_close(plain[:, rows].float(), expected.detach(), ROW_RTOL[torch.bfloat16], row_dims=1)


_SHARED_CASES = [
    pytest.param(top_k, *mode, mask, id=f"top{top_k}-{mode_name}-{mask}")
    for top_k in (5, 64)
    for mode_name, mode in _MODES.items()
    for mask in ("none", "packed")
]


@pytest.mark.local
@pytest.mark.parametrize(("top_k", "device", "dtype", "autocast", "mask"), _SHARED_CASES)
def test_shared_indices(top_k, device, dtype, autocast, mask):
    # A consumer attends to the producer's keys. Its attention distribution trains the producer's indexer.
    torch_device = torch.device(device)
    backend = EagerSdpaBackendConfig() if device == "cpu" else None
    producer_setup = _Setup("mla", top_k, 37)
    producer = producer_setup.build(backend).to(torch_device, dtype)
    consumer = _Setup("mla", top_k, 37, reuse_indices=True).build(backend).to(torch_device, dtype)
    producer.reset_parameters()
    consumer.reset_parameters()
    producer_ref, consumer_ref = copy.deepcopy(producer).float(), copy.deepcopy(consumer).float()
    x, rope, varlen, segments, _, _ = _inputs(producer_setup, mask, device, dtype)
    y = torch.randn_like(x, requires_grad=True)

    precision = torch.bfloat16 if autocast else dtype
    with torch.autocast(device, torch.bfloat16, enabled=autocast):
        _, routing = producer(x, rope, varlen, return_indexer_loss=True, return_routing=True)
        out, kl = consumer(y, rope, varlen, routing=routing, return_indexer_loss=True)

    rope_ref = tuple(t.float() for t in rope)
    allowed = ref.allowed_keys(37, torch_device, segments, None)
    keys = allowed.expand(x.size(0), -1, -1) if routing.indices is None else ref.selection_mask(routing.indices, 37)
    y_ref = y.detach().float().requires_grad_()
    expected = ref.sparse_attention(consumer_ref, y_ref, rope_ref, keys, None)
    logits, _ = ref.attention_logits(consumer_ref, y_ref, rope_ref, None)
    scores = ref.index_scores(producer_ref, x.float(), rope_ref, producer_setup.index_heads, 32)
    expected_kl = ref.indexer_kl(scores, logits, keys, None)
    assert_rows_close(out.float(), expected, ROW_RTOL[precision], row_dims=1)
    kl_tolerance = kl_tolerance_for(precision)
    assert_close(kl, expected_kl, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    actual = torch.autograd.grad(kl, list(producer.indexer.parameters()))
    wanted = torch.autograd.grad(expected_kl, list(producer_ref.indexer.parameters()))
    for name, got, want in zip((n for n, _ in producer.indexer.named_parameters()), actual, wanted, strict=True):
        assert_angle_and_norm_close(got, want, _indexer_tolerance(precision), name=name)


@pytest.mark.local
def test_shared_indices_require_the_producer_mode():
    producer = _Setup("mla", 3, 37).build(EagerSdpaBackendConfig())
    consumer = _Setup("mla", 3, 37, reuse_indices=True).build(EagerSdpaBackendConfig())
    x, rope, varlen, _, _, _ = _inputs(_Setup("mla", 3, 37), "packed", "cpu", torch.float32)
    with pytest.raises(ValueError, match="requires routing"):
        consumer(x, rope, varlen)
    _, routing = producer(x, rope, varlen, indexer_warmup=True, return_routing=True)
    with pytest.raises(ValueError, match="same warm-up mode"):
        consumer(x, rope, varlen, routing=routing)


@pytest.mark.local
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_key_value_heads": 3}, "positive multiple"),
        ({"index_top_k": 0}, "must be positive"),
        ({"rope_dim": 48}, "must not exceed"),
    ],
)
def test_invalid_configuration(kwargs, match):
    args = {
        "hidden_size": _HIDDEN,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_top_k": 4,
        "qk_norm_eps": None,
        "rope_style": RotaryEmbeddingStyle.HALF,
        "rope_dim": 16,
    }
    with pytest.raises(ValueError, match=match):
        GroupedQuerySparseAttention(**(args | kwargs))
