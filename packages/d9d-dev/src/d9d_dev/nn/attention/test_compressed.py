import pytest
import torch
from d9d.nn.attention import CompressedSparseAttention, VarlenMetadata
from d9d_kernel.compressed import compressed_attention


@pytest.mark.local
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
@pytest.mark.parametrize("ratio", [4, 128])
def test_sink_local_and_compressed_gradients(device, ratio):
    torch.manual_seed(12)
    n = ratio + 7
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    q, k, c, sink = (
        torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
        for shape in [(2, n, 3, 16), (2, n, 16), (2, n // ratio, 16), (3,)]
    )
    ids = (
        (torch.arange(n, device=device).add(1).div(ratio, rounding_mode="floor") - 1).int().expand(2, -1).unsqueeze(-1)
        if ratio == 4
        else None
    )
    y = compressed_attention(q, k, c, ids, sink, 3, ratio)
    rows = []
    for i in range(n):
        visible = (i + 1) // ratio
        cache = torch.cat(
            [k[:, max(0, i - 2) : i + 1], c[:, (max(0, visible - 1) if ratio == 4 else 0) : visible]], 1
        ).float()
        score = q[:, i].float() @ cache.transpose(1, 2) * 16**-0.5
        probs = torch.cat((score, sink.float().expand(2, 3)[..., None]), -1).softmax(-1)[..., :-1]
        rows.append((probs @ cache).to(dtype))
    ref = torch.stack(rows, 1)
    w = torch.randn_like(y)
    tol = 0.045 if device == "cuda" else 1e-5
    torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
    for a, b in zip(
        torch.autograd.grad(y, (q, k, c, sink), w), torch.autograd.grad(ref, (q, k, c, sink), w), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.local
@pytest.mark.parametrize("ratio", [4, 128])
def test_layer_segment_isolation_and_training(ratio):
    torch.manual_seed(17)
    m = CompressedSparseAttention(
        32, 4, 16, 16, 2, 8, compress_ratio=ratio, window_size=8, index_n_heads=2, index_head_dim=16, index_top_k=2
    )
    n = ratio + 17
    x = torch.randn(1, n, 32, requires_grad=True)
    cos = torch.ones(1, n, 8)
    sin = torch.zeros_like(cos)
    cu = VarlenMetadata(torch.tensor([0, 8, n], dtype=torch.int32), n - 8)
    y, kl = m(x, (cos, sin), cu, return_indexer_loss=True)
    expected = []
    losses = []
    for a, b in [(0, 8), (8, n)]:
        yr, lr = m(x[:, a:b], (cos[:, a:b], sin[:, a:b]), return_indexer_loss=True)
        expected.append(yr)
        losses.append(lr * (b - a) / n)
    torch.testing.assert_close(y, torch.cat(expected, 1))
    torch.testing.assert_close(kl, sum(losses))
    (y.square().sum() + kl).backward()
    for p in (x, *m.parameters()):
        assert p.grad is not None
        assert p.grad.isfinite().all()


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("ratio", [4, 128])
def test_cuda_compressed_layer_under_autocast(ratio):
    torch.manual_seed(19)
    n = 2 * ratio + 3
    model = CompressedSparseAttention(
        64, 4, 64, 32, 2, 16, compress_ratio=ratio, index_head_dim=32, index_n_heads=4, index_top_k=3
    ).cuda()
    x = torch.randn(1, n, 64, device="cuda", requires_grad=True)
    rope = (x.new_ones(1, n, 16), x.new_zeros(1, n, 16))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out, aux = model(x, rope, return_indexer_loss=True)
    (out.float().square().mean() + aux).backward()
    assert out.dtype == torch.bfloat16
    for p in (x, *model.parameters()):
        assert p.grad is not None
        assert p.grad.isfinite().all()


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_disabled_sink_and_empty_first_tile():
    x = torch.ones(1, 40, 16, device="cuda", dtype=torch.bfloat16)
    q = torch.zeros_like(x).unsqueeze(2)
    y = compressed_attention(q, x, x[:, :0], None, torch.full((1,), -torch.inf, device=x.device), 40, 128)
    torch.testing.assert_close(y, x.unsqueeze(2))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize(("top_k", "retain"), [(2, True), (8, False)])
def test_indexer_kl_matches_dense_teacher_with_wide_heads(top_k, retain, monkeypatch):
    from d9d_kernel.compressed import kl

    if not retain:
        monkeypatch.setattr(kl, "_SAVED_SCORE_ELEMENTS", 0)
    torch.manual_seed(71)
    b, n, heads, dim = 2, 23, 3, 512
    idx = (
        CompressedSparseAttention(
            32,
            heads,
            dim,
            16,
            1,
            8,
            compress_ratio=4,
            window_size=3,
            index_n_heads=2,
            index_head_dim=16,
            index_top_k=top_k,
        )
        .cuda()
        .bfloat16()
        .indexer
    )
    x, latent, q, local, compressed = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for shape in ((b, n, 32), (b, n, 16), (b, n, heads, dim), (b, n, dim), (b, n // 4, dim))
    )
    cos = x.new_ones(b, n, 8)
    sin = torch.zeros_like(cos)
    sink = torch.randn(heads, device="cuda")
    ids, loss = idx(x, latent, cos, sin, q, local, compressed, sink, 3, True)
    iq = idx.query(latent).unflatten(-1, (2, 16))
    ik = idx.keys(x, cos, sin)
    gates = idx.gate(x) * 32**-0.5
    dots = torch.einsum("bshd,bkd->bshk", iq.float(), ik.float())
    scores = (dots.relu() * gates[..., None].float()).sum(2)
    ref = scores.new_zeros(())
    for batch in range(b):
        for row in range(3, n):
            selected = ids[batch, row]
            selected = selected[selected >= 0].long()
            cache = torch.cat((local[batch, row - 2 : row + 1], compressed[batch, selected])).float()
            logits = q[batch, row].float() @ cache.T * dim**-0.5
            probs = torch.cat((logits, sink[:, None]), -1).softmax(-1)[:, 3:-1].sum(0)
            target = probs / probs.sum()
            ref = ref + (target * (target.log() - scores[batch, row, selected].log_softmax(0))).sum()
    torch.testing.assert_close(loss, ref, rtol=0.015, atol=0.002)
    for a, e in zip(
        torch.autograd.grad(loss, tuple(idx.parameters())),
        torch.autograd.grad(ref, tuple(idx.parameters())),
        strict=True,
    ):
        torch.testing.assert_close(a, e, rtol=0.025, atol=0.012)


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_shared_compressed_value_accumulates_in_float32(dtype):
    n = 4096
    q = torch.zeros(1, n, 1, 1, dtype=dtype)
    local = torch.zeros(1, n, 1, dtype=dtype)
    compressed = torch.ones(1, n // 4, 1, dtype=dtype, requires_grad=True)
    ids = torch.zeros(1, n, 1, dtype=torch.int32)
    y = compressed_attention(q, local, compressed, ids, torch.tensor([-torch.inf]), 1, 4)
    y.float().sum().backward()
    torch.testing.assert_close(compressed.grad[0, 0, 0], torch.tensor((n - 3) / 2, dtype=dtype), rtol=0, atol=0)


@pytest.mark.local
def test_compressed_kl_rejects_missing_gates():
    from d9d_kernel.compressed import compressed_indexer_kl

    q = torch.zeros(1, 16, 2, 8)
    k = torch.zeros(1, 4, 8)
    ids = torch.zeros(1, 16, 2, dtype=torch.int32)
    with pytest.raises(ValueError, match="gates"):
        compressed_indexer_kl(q, k, torch.ones(1, 1, 2), ids, q, q[:, :, 0], k, torch.ones(2), 4)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("sink_value", [torch.inf, -torch.inf])
@pytest.mark.parametrize("empty", [False, True])
def test_compressed_kl_teacher_mass(sink_value, empty):
    from d9d_kernel.compressed import compressed_indexer_kl

    q = torch.full((1, 8, 2, 16), torch.nan if empty else 1.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = q[:, :2, 0].detach()
    ids = torch.arange(2, dtype=torch.int32, device=q.device).repeat(1, 8, 1)
    if empty:
        ids.fill_(-1)
    sink = q.new_full((2,), sink_value)
    gates = q.new_ones(q.shape[:3], requires_grad=True)
    loss = compressed_indexer_kl(q, k, gates, ids, q.detach(), q[:, :, 0].detach(), k, sink, 4)
    grad, grad_gate = torch.autograd.grad(loss, (q, gates))
    if not empty and sink_value == torch.inf:
        assert loss.isnan()
        assert grad.isnan().any()
    else:
        assert loss == 0
        assert grad.count_nonzero() == 0
        assert grad_gate.count_nonzero() == 0


@pytest.mark.local
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="H100 prefix attention"
)
def test_hca_prefix_at_window_and_chunk_boundaries(monkeypatch):
    from d9d_kernel.compressed import attention

    monkeypatch.setattr(attention, "_MIN_HCA_PREFIX_SEQUENCE", 128)
    torch.manual_seed(172)
    n, h, d = 4103, 16, 512
    device = torch.device("cuda")
    q, local, compressed = (
        torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        for shape in ((1, n, h, d), (1, n, d), (1, n // 128, d))
    )
    sink = torch.randn(h, device=device, requires_grad=True)
    tested = (0, 126, 127, 128, 254, 255, 256, 4094, 4095, 4096, 4097, 4102)
    y = attention.compressed_attention(q, local, compressed, None, sink, 128, 128)
    cotangent = torch.randn_like(y[:, tested])
    actual = torch.autograd.grad(y[:, tested], (q, local, compressed, sink), cotangent)
    reference = []
    for row in tested:
        keys = torch.cat((local[0, max(0, row - 127) : row + 1], compressed[0, : (row + 1) // 128]), 0).float()
        logits = q[0, row].float() @ keys.T * d**-0.5
        weights = torch.cat((logits, sink[:, None]), 1).softmax(1)[:, :-1]
        reference.append(weights @ keys)
    expected_out = torch.stack(reference)[None]
    expected = torch.autograd.grad(expected_out, (q, local, compressed, sink), cotangent.float())
    torch.testing.assert_close(y[:, tested].float(), expected_out, atol=0.01, rtol=0.015)
    for result, target in zip(actual, expected, strict=True):
        torch.testing.assert_close(result.float(), target.float(), atol=0.02, rtol=0.025)

    with torch.no_grad():
        compressed[:, -1, 0] = torch.nan
        masked = attention.compressed_attention(q, local, compressed, None, sink, 128, 128)
        assert masked[:, :4095].isfinite().all()
        assert masked[:, 4095:].isnan().all()
