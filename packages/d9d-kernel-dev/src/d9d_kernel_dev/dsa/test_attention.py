from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from d9d_kernel.dsa import indexed_attention

pytestmark = [pytest.mark.local, pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")]


@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim", "value_dim", "count"),
    [
        (4, 4, 192, 128, 35),
        (12, 3, 64, 40, 35),
        (67, 1, 32, 16, 35),
        (64, 1, 384, 256, 35),
        (8, 2, 128, 128, 2048),
        (8, 2, 128, 128, 2051),
    ],
)
@pytest.mark.parametrize("with_bias", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_indexed_attention_output_and_gradients(heads, kv_heads, dim, value_dim, count, with_bias, dtype, monkeypatch):
    from d9d_kernel.dsa import attention

    batch, seq = 2, 73
    q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq, kv_heads, dim, device="cuda", dtype=q.dtype, requires_grad=True)
    v = torch.randn(batch, seq, kv_heads, value_dim * 2, device="cuda", dtype=q.dtype)[..., :value_dim].requires_grad_()
    indices = torch.rand(batch, seq, seq, device="cuda").topk(min(seq, count)).indices.int()
    if count > seq:
        # Exercise a partial final query chunk and distribute valid keys across all key splits.
        monkeypatch.setattr(attention, "_MIN_SPLIT_SEQUENCE", seq)
        monkeypatch.setattr(attention, "_SPLIT_DQ_ELEMENTS", batch * 28 * heads * dim)
        padded = indices.new_full((batch, seq, count), -1)
        padded[..., torch.linspace(0, count - 1, seq, device=q.device).long()] = indices
        indices = padded
    indices[:, 0] = -1
    indices[:, 1, 1:] = -1
    selected = torch.zeros(batch, seq, seq + 1, device="cuda", dtype=torch.bool)
    selected.scatter_(-1, indices.long().masked_fill(indices < 0, seq), True)
    bias = None
    if with_bias:
        bias = torch.randn(batch, heads, 1, seq, device="cuda", dtype=torch.float64)
        bias[:, 0] = -torch.inf
    actual = indexed_attention(q, k, v, indices, bias, dim**-0.5)

    q_ref, k_ref, v_ref = (t.detach().float().requires_grad_() for t in (q, k, v))
    logits = q_ref.transpose(1, 2) @ k_ref.repeat_interleave(heads // kv_heads, dim=2).permute(0, 2, 3, 1)
    logits = logits.mul(dim**-0.5).masked_fill(~selected[:, None, :, :seq], -torch.inf)
    if bias is not None:
        logits = logits + bias.float()
    empty = logits.isneginf().all(-1, keepdim=True)
    probabilities = logits.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    expected = (probabilities @ v_ref.repeat_interleave(heads // kv_heads, dim=2).transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.008)
    grad = torch.randn_like(actual).transpose(0, 1).contiguous().transpose(0, 1)
    actual_grads = torch.autograd.grad(actual, (q, k, v), grad)
    reference_grads = torch.autograd.grad(expected, (q_ref, k_ref, v_ref), grad.float())
    for computed, reference in zip(actual_grads, reference_grads, strict=True):
        assert (computed.float() - reference).norm() < 0.012 * reference.norm()
    assert actual[:, 0].count_nonzero() == 0
    assert actual_grads[0][:, 0].count_nonzero() == 0


@pytest.mark.parametrize("value_dim", [128, 160])
def test_dense_training_dispatch_matches_indexed_kernel(value_dim):
    from d9d_kernel.dsa import IndexedKeys

    seq = 128
    q = torch.randn(1, seq, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = (torch.randn(1, seq, 2, d, device="cuda", dtype=q.dtype, requires_grad=True) for d in (128, value_dim))
    ids = torch.rand(1, seq, seq, device="cuda").topk(seq // 2).indices.int()
    scale = 128**-0.5
    actual = IndexedKeys(ids, None).attend(q, k, v, scale, is_causal=True)
    causal_ids = ids.masked_fill(ids > torch.arange(seq, device=q.device)[:, None], -1)
    ref = indexed_attention(q, k, v, causal_ids, None, scale)
    torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.01)
    grad = torch.randn_like(actual)
    for a, b in zip(
        torch.autograd.grad(actual, (q, k, v), grad), torch.autograd.grad(ref, (q, k, v), grad), strict=True
    ):
        assert (a.float() - b.float()).norm() < 0.015 * b.float().norm()


def test_fp16_large_score_gradient_stays_finite():
    shape = (1, 2, 1, 16)
    q = torch.full((1, 2, 4, 16), 0.01, dtype=torch.float16, device="cuda", requires_grad=True)
    k = torch.tensor([0.001, -0.001], device=q.device, dtype=q.dtype).view(1, 2, 1, 1).expand(shape).requires_grad_()
    v = torch.tensor([8, -8], device=q.device, dtype=q.dtype).view(1, 2, 1, 1).expand(shape).requires_grad_()
    ids = torch.arange(2, device=q.device).expand(1, 2, 2)
    out = indexed_attention(q, k, v, ids, None, 1.0)
    grad = torch.full_like(out, 8192)
    actual = torch.autograd.grad(out, (q, k, v), grad)
    qf, kf, vf = (t.detach().float().requires_grad_() for t in (q, k, v))
    scores = qf.transpose(1, 2) @ kf.permute(0, 2, 3, 1)
    ref = (scores.softmax(-1) @ vf.transpose(1, 2)).transpose(1, 2)
    for result, expected in zip(actual, torch.autograd.grad(ref, (qf, kf, vf), grad.float()), strict=True):
        torch.testing.assert_close(result.float(), expected, rtol=0.001, atol=0.01)


def test_large_head_stride_uses_64_bit_offsets():
    from d9d_kernel.dsa.selected_kl import selected_kl

    # Keep both the correct and the wrapped address in the allocation.
    stride = 2**30
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Requires 12 GiB free for a stride larger than INT32_MAX.")
    storage = torch.empty(5 * stride + 2, device="cuda", dtype=torch.bfloat16)
    storage[:2] = 0
    storage[stride : stride + 2] = 0
    bias = storage[2 * stride :].as_strided((1, 4, 1, 2), (0, stride, 0, 1))
    bias[..., 0] = torch.arange(4, device=storage.device).view(1, 4, 1)
    bias[..., 1] = 0
    q = torch.zeros(1, 2, 4, 16, device=storage.device, dtype=storage.dtype)
    k = q[:, :, :1]
    v = torch.ones_like(k)
    v[:, 0] = 0
    ids = torch.arange(2, device=q.device).expand(1, 2, 2)
    torch.testing.assert_close(
        indexed_attention(q, k, v, ids, bias, 1), indexed_attention(q, k, v, ids, bias.contiguous(), 1)
    )

    index_q, index_k = q[:, :, :1], k.squeeze(2)
    gates = torch.ones_like(index_q[..., 0])
    args = index_q, index_k, gates, ids, q, k
    torch.testing.assert_close(selected_kl(*args, bias, 1.0), selected_kl(*args, bias.contiguous(), 1.0))


@pytest.mark.parametrize("capture", [False, True], ids=["concurrent-streams", "cuda-graph"])
def test_first_training_launch(capture):
    def run(seq):
        with torch.cuda.stream(torch.cuda.Stream()):
            q, k, v, grad = torch.randn(4, 1, seq, 1, 32, dtype=torch.bfloat16, device="cuda").unbind()
            inputs = tuple(t.requires_grad_() for t in (q, k, v))
            ids = torch.arange(seq, device=q.device).expand(1, seq, seq).contiguous()

            def step():
                out = indexed_attention(*inputs, ids, None, 32**-0.5)
                return out, *torch.autograd.grad(out, inputs, grad)

            if capture:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = step()
                graph.replay()
            else:
                result = step()

            qr, kr, vr = (t.detach().float().requires_grad_() for t in inputs)
            probabilities = ((qr[:, :, 0] @ kr[:, :, 0].transpose(1, 2)) * 32**-0.5).softmax(-1)
            ref = (probabilities @ vr[:, :, 0]).unsqueeze(2)
            for actual, expected in zip(
                result, (ref, *torch.autograd.grad(ref, (qr, kr, vr), grad.float())), strict=True
            ):
                torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.005)

    if capture:
        run(57)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, (59, 61)))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_selected_kl_with_masked_heads_and_padded_slots(dtype):
    from d9d_kernel.dsa.selected_kl import selected_kl

    # A query chunk with a wide selection spans several head tiles. Repeated slots accumulate into the same key.
    batch, chunk, seq, heads, index_heads, count, dim = 2, 3, 73, 33, 35, 1025, 16
    device = torch.device("cuda")
    q = torch.randn(batch, chunk, index_heads, dim, device=device, dtype=dtype).requires_grad_()
    k = torch.randn(batch, seq, dim, device=device, dtype=dtype).requires_grad_()
    gates = torch.randn(batch, index_heads, chunk, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
    qt = torch.randn(batch, chunk, heads, dim, device=device, dtype=dtype) * 100
    kt = torch.randn(batch, seq, 1, dim, device=device, dtype=dtype)
    ids = torch.randint(seq, (batch, chunk, count), device=device)
    ids[..., ::3] = seq
    ids[:, 0] = -1
    bias = torch.randn(batch, heads, chunk, seq, device=device)
    bias[:, ::2] = -torch.inf
    actual = selected_kl(q, k, gates, ids, qt, kt, bias, 0.25)

    safe = ids.clamp(0, seq - 1)
    batches = torch.arange(batch, device=device)[:, None, None]
    selected_bias = bias.transpose(1, 2).gather(-1, safe.unsqueeze(2).expand(-1, -1, heads, -1))
    invalid = ((ids < 0) | (ids >= seq)).unsqueeze(2)
    teacher = (qt.float() @ kt[batches, safe, 0].float().transpose(-1, -2) * 0.25 + selected_bias).masked_fill(
        invalid, -torch.inf
    )
    active = teacher.isfinite().any(-1, keepdim=True)
    target = teacher.masked_fill(~active, 0).softmax(-1).masked_fill(~active, 0).sum(2) / active.sum(2).clamp_min(1)
    qr, kr, wr = (t.detach().float().requires_grad_() for t in (q, k, gates))
    dots = qr @ kr[batches, safe].transpose(-1, -2)
    scores = ((dots * dim**-0.5).relu() * wr.unsqueeze(-1)).sum(2) + selected_bias.amax(2)
    scores = scores.masked_fill(invalid.squeeze(2), -torch.inf)
    logp = scores.masked_fill(scores.isneginf().all(-1, keepdim=True), 0).log_softmax(-1).masked_fill(target == 0, 0)
    expected = (torch.special.xlogy(target, target) - target * logp).sum()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    for result, ref in zip(
        torch.autograd.grad(actual, (q, k, gates)), torch.autograd.grad(expected, (qr, kr, wr)), strict=True
    ):
        torch.testing.assert_close(result.float(), ref, rtol=0.01, atol=0.003)

    with torch.no_grad():
        q[0, 1, 0, 0] = torch.nan
        assert selected_kl(q, k, gates, ids, qt, kt, bias, 0.25).isnan()


@pytest.mark.parametrize("nonfinite", [None, "unused_value", "query", "output_grad"])
@pytest.mark.parametrize("block_size", [1, 4])
def test_wide_key_tiles_preserve_selected_gradients(monkeypatch, nonfinite, block_size):
    from d9d_kernel.dsa import attention, owner

    torch.manual_seed(729)
    seq, heads, dim = 53, 8, 128
    tensors = [
        torch.randn(1, seq, h, 2 * dim, device="cuda", dtype=torch.bfloat16)[..., ::2] for h in (heads, 2, 2, heads)
    ]
    q, k, v, grad = tensors
    ids = torch.full((1, seq, 2051), -1, device=q.device, dtype=torch.int64)
    selected = torch.rand(seq, seq - 1, device=q.device).argsort(-1)[:, :5]
    ids[0, :, ::411] = selected
    ids[:, :2] = -1
    # Revisit both tiles after a different tile and a gap in the selected slots.
    ids[0, 2].fill_(-1)
    ids[0, 2, :11] = ids.new_tensor([32, 33, 1, 16, 2, -1, 34, 35, 18, 17, 20])
    ids[:, 3, 42] = 2**34
    if nonfinite == "unused_value":
        v[:, -1] = torch.nan
    elif nonfinite == "query":
        q[0, 3, 0, 1] = torch.nan
    elif nonfinite == "output_grad":
        grad[0, 5, 0, 3] = torch.nan
    inputs = tuple(t.requires_grad_() for t in (q, k, v))

    def gradients():
        out = indexed_attention(*inputs, ids, None, dim**-0.5, block_size=block_size)
        return torch.autograd.grad(out, inputs, grad)

    reference = gradients()
    monkeypatch.setattr(attention, "_MIN_SPLIT_SEQUENCE", seq)
    monkeypatch.setattr(attention, "_KEY_TILE_PREFIX", 23)
    monkeypatch.setattr(owner, "_QUERY_CHUNK", 17)
    for actual, expected in zip(gradients(), reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.005, equal_nan=True)


@pytest.mark.parametrize("axis", ["head", "feature"])
def test_key_tiles_large_strides(monkeypatch, axis):
    from d9d_kernel.dsa import attention

    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("Requires 6 GiB free for a view spanning more than INT32_MAX elements.")
    seq, dim = 17, 128
    q = torch.randn(1, seq, 12, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    strides = (0, dim, 2**30, 1) if axis == "head" else (0, 3, 1, (2**31 - 1) // (dim - 1) + 1)
    storage = q.new_empty((seq - 1) * strides[1] + 2 * strides[2] + (dim - 1) * strides[3] + 1)
    kv = storage.as_strided((1, seq, 3, dim), strides)
    kv.copy_(torch.randn_like(kv.contiguous()))
    k, v = kv.detach().requires_grad_(), kv.detach().requires_grad_()
    ids = torch.full((1, seq, 2051), -1, device=q.device, dtype=torch.int32)
    ids[..., :seq] = torch.arange(seq, device=q.device)
    grad = torch.randn_like(q)

    def gradients():
        y = indexed_attention(q, k, v, ids, None, dim**-0.5, block_size=4)
        return torch.autograd.grad(y, (q, k, v), grad)

    reference = gradients()
    monkeypatch.setattr(attention, "_MIN_SPLIT_SEQUENCE", seq)
    for result, expected in zip(gradients(), reference, strict=True):
        torch.testing.assert_close(result, expected, rtol=0.01, atol=0.005)


@pytest.mark.parametrize(
    ("heads", "dim", "value_dim", "query_dtype"),
    [(16, 576, 512, torch.bfloat16), (4, 64, 32, torch.bfloat16), (4, 64, 32, torch.float32)],
)
def test_shared_values_match_dense_gradient(heads, dim, value_dim, query_dtype):
    from d9d_kernel.dsa import IndexedKeys

    torch.manual_seed(19)
    batch, seq = 2, 33
    q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=query_dtype).requires_grad_()
    k = torch.randn(batch, seq, 1, dim * 2, device="cuda", dtype=torch.bfloat16)[..., ::2].requires_grad_()
    rows = torch.arange(seq, device=q.device)
    ids = rows[:, None] - torch.arange(17, device=q.device)
    ids[0] = -1
    ids = ids.to(torch.int32).expand(batch, -1, -1).contiguous()
    out = IndexedKeys(ids, None).attend(q, k, value_dim, dim**-0.5)
    grad = torch.randn_like(out)
    dq, dk = torch.autograd.grad(out, (q, k), grad)

    query = q.detach().float().requires_grad_()
    key = k.detach().float().requires_grad_()
    allowed = (rows[None, :] <= rows[:, None]) & (rows[None, :] > rows[:, None] - 17)
    ref = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        key[..., :value_dim].transpose(1, 2),
        attn_mask=allowed & (rows[:, None] > 0),
        enable_gqa=True,
    ).transpose(1, 2)
    ref_dq, ref_dk = torch.autograd.grad(ref, (query, key), grad.float())
    for actual, expected in (
        (out, ref),
        (dq, ref_dq),
        (dk[..., :value_dim], ref_dk[..., :value_dim]),
        (dk[..., value_dim:], ref_dk[..., value_dim:]),
    ):
        assert torch.linalg.vector_norm(actual.float() - expected) < 0.015 * torch.linalg.vector_norm(expected)
    assert torch.count_nonzero(out[:, 0]) == 0


@pytest.mark.parametrize("nonfinite", [False, True])
def test_latent_key_ranges_match_unsorted_backward(monkeypatch, nonfinite):
    from d9d_kernel.dsa import backward

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("The absorbed MLA fast path requires Hopper.")
    torch.manual_seed(127)
    seq = 73
    q, k, grad = (
        torch.randn(1, seq, heads, width * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
        for heads, width in [(16, 576), (1, 576), (16, 512)]
    )
    ids = torch.full((1, seq, 2051), -1, device=q.device, dtype=torch.int64)
    ids[..., ::11] = torch.randint(seq - 1, ids[..., ::11].shape, device=q.device)
    ids[..., 1] = 2**34
    ids[:, 0] = -1
    ids[:, 1, :2048] = 16
    if nonfinite:
        k[:, -1] = torch.nan  # Never selected.
        q[0, 3, 0, -1] = torch.nan
        grad[0, 5, 0, 3] = torch.nan
    inputs = q.requires_grad_(), k.requires_grad_()

    def gradients(block_size):
        out = indexed_attention(q, k, 512, ids, None, 576**-0.5, block_size=block_size)
        return torch.autograd.grad(out, inputs, grad)

    reference = gradients(1)
    monkeypatch.setattr(backward, "_MIN_BANDED_SEQUENCE", seq)
    monkeypatch.setattr(backward, "_KEY_BAND", 16)
    monkeypatch.setattr(backward, "_QUERY_CHUNK", 13)
    for result, expected in zip(gradients(4), reference, strict=True):
        torch.testing.assert_close(result, expected, rtol=0.01, atol=0.005, equal_nan=True)
