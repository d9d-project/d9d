import pytest
import torch
from d9d.nn.attention import QwenSparseAttention, VarlenMetadata
from d9d.nn.attention.qsa.routing import Microblocks
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb


@pytest.mark.local
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_layer_and_gradients_against_token_loop(device):
    torch.manual_seed(18)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = QwenSparseAttention(
        32, 4, 2, 16, RotaryEmbeddingStyle.HALF, rope_dim=8, index_head_dim=16, index_n_heads=4, token_budget=8
    ).to(device, dtype)
    n = 27
    x = torch.randn(1, n, 32, device=device, dtype=dtype, requires_grad=True)
    rope = tuple(t[None] for t in prepare_rotary_cos_sin_emb(10000, 8, n, x.device, dtype, RotaryEmbeddingStyle.HALF))
    ends = [5, 7, 27]
    packed = VarlenMetadata(torch.tensor([0, *ends], device=device, dtype=torch.int32), 20)
    output, aux = model(x, rope, packed, return_indexer_loss=True)
    warm = model.indexer_loss(x, rope, packed)
    tq, tk, v = model.attention.project_query_key_value(x, rope)
    tk = tk.repeat_interleave(2, dim=2)
    v = v.repeat_interleave(2, dim=2)
    iq = model.index_q_norm(model.index_q_proj(x.detach()).unflatten(-1, (4, 16)))
    iq = model._rotate(iq, *rope)
    key = model.index_k_proj(x.detach())
    values = []
    losses = [x.new_zeros((), dtype=torch.float32) for _ in range(2)]
    start = 0
    for end in ends:
        for i in range(start, end):
            count = (i + 1 - start) // 4
            beginnings = torch.arange(count, device=device) * 4 + start
            tail = list(range(start + count * 4, i + 1))
            if count:
                pooled = key[:, start : start + count * 4].reshape(1, count, 4, 16).float().mean(2).to(dtype)
                ik = model._rotate(
                    model.index_k_norm(pooled).unsqueeze(2), rope[0][:, beginnings], rope[1][:, beginnings]
                )
                score = (iq[0, i, :, None].float() * ik[0, :, 0].float()).sum(-1).relu().sum(0)
            for mode in range(2):
                chosen = score.topk(min(2, count)).indices.tolist() if count and mode == 0 else list(range(count))
                ids = [start + 4 * b + t for b in chosen for t in range(4)] + tail
                dots = (tq[0, i, :, None].float() * tk[0, ids].transpose(0, 1).float()).sum(-1) * 16**-0.5
                prob = dots.softmax(-1)
                if mode == 0:
                    values.append((prob[:, :, None] * v[0, ids].transpose(0, 1).float()).sum(1).to(dtype))
                if chosen:
                    target = prob.detach().mean(0)[: len(chosen) * 4].reshape(-1, 4).amax(1)
                    target = target / target.sum()
                    losses[mode] = losses[mode] + (target * (target.log() - score[chosen].log_softmax(0))).sum()
        start = end
    expected = model.attention.o_proj(torch.stack(values).flatten(1)[None] * model.attention.gate_proj(x).sigmoid())
    tol = 0.035 if device == "cuda" else 2e-5
    torch.testing.assert_close(output, expected, rtol=tol, atol=tol)
    torch.testing.assert_close(aux, losses[0] / n, rtol=tol, atol=tol)
    torch.testing.assert_close(warm, losses[1] / n, rtol=tol, atol=tol)
    weights = torch.randn_like(output)
    params = (x, *model.parameters())
    got = torch.autograd.grad((output * weights).sum() + aux + warm, params)
    want = torch.autograd.grad((expected * weights).sum() + sum(losses) / n, params)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.local
def test_layout_restarts_blocks_and_tail_at_each_document():
    packed = VarlenMetadata(torch.tensor([0, 3, 10, 12], dtype=torch.int32), 7)
    layout = Microblocks.build(12, torch.device("cpu"), packed)
    q = torch.ones(1, 12, 2, 16)
    keys = torch.ones(1, 3, 16)
    tokens = layout.tokens(layout.select(q, keys, 2), 0)
    for row in range(12):
        start = 0 if row < 3 else 3 if row < 10 else 10
        assert sorted(tokens[0, row][tokens[0, row] >= 0].tolist()) == list(range(start, row + 1))


@pytest.mark.local
def test_normalized_teacher_short_documents_have_zero_kl():
    model = QwenSparseAttention(
        16, 4, 2, 8, RotaryEmbeddingStyle.HALF, rope_dim=4, index_n_heads=2, index_head_dim=8, qk_norm_eps=1e-6
    )
    model.reset_parameters()
    x = torch.randn(1, 7, 16, requires_grad=True)
    rope = (x.new_ones(1, 7, 4), x.new_zeros(1, 7, 4))
    packed = VarlenMetadata(torch.tensor([0, 2, 4, 7], dtype=torch.int32), 3)
    y, kl = model(x, rope, packed, return_indexer_loss=True)
    warm = model.indexer_loss(x, rope, packed)
    torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=0)
    torch.testing.assert_close(warm, torch.zeros_like(warm), rtol=0, atol=0)
    (y.sum() + kl + warm).backward()
    assert torch.count_nonzero(model.index_q_proj.weight.grad) == 0


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("nonfinite", [False, True])
def test_native_kl_keeps_teacher_normalization(nonfinite):
    from d9d.nn.attention.qsa.loss import block_kl
    from d9d_kernel.qsa.kl import selected_block_kl

    torch.manual_seed(24)
    n = 8
    q = torch.randn(1, n, 4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 2, 16, device=q.device, dtype=q.dtype, requires_grad=True)
    tq = torch.zeros(1, n, 2, 16, device=q.device, dtype=q.dtype)
    tq[:, :, 0, 0] = 2**27
    tq[:, :, 1, 1] = 1.0
    tk = torch.zeros(1, n, 1, 16, device=q.device, dtype=q.dtype)
    tk[:, :, :, 0] = 1.0
    tk[:, 4:, :, 1] = 10.0
    if nonfinite:
        tk[:, -1, :, 0] = torch.nan
    layout = Microblocks.build(n, q.device, None)
    chosen = layout.select(q, k, 2)
    result = selected_block_kl(q, k, tq, tk, chosen, layout.tokens(chosen, 0), 1.0)
    expected = block_kl(q.float(), k.float(), tq.float(), tk.float(), chosen, layout.tokens(chosen, 0), 1.0)
    torch.testing.assert_close(result, expected, rtol=3e-4, atol=2e-6, equal_nan=True)
    for got, want in zip(torch.autograd.grad(result, (q, k)), torch.autograd.grad(expected, (q, k)), strict=True):
        torch.testing.assert_close(got, want, rtol=0.015, atol=0.002, equal_nan=True)


@pytest.mark.local
def test_budget_covering_all_blocks_keeps_document_boundaries():
    from d9d.nn.attention.qsa.routing import Microblocks

    n = 15
    layout = Microblocks.build(
        n, torch.device("cpu"), VarlenMetadata(torch.tensor([0, 3, 3, 11, n], dtype=torch.int32), 8)
    )
    ids = layout.select(torch.zeros(1, n, 2, 8), torch.zeros(1, n // 4, 8), n // 4)
    tokens = layout.tokens(ids, 0)
    for start, end in ((0, 3), (3, 11), (11, 15)):
        for row in range(start, end):
            valid = tokens[0, row]
            assert valid[valid >= 0].tolist() == list(range(start, row + 1))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_long_router_matches_topk_slots(monkeypatch):
    from d9d_kernel.qsa.routing import block_scores, select_blocks

    monkeypatch.setenv("D9D_DSA_TOPK_BACKEND", "torch")
    batch, seq, count = 2, 65543, 512
    width = seq // 4
    q = torch.ones(batch, seq, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(batch, width, 128, device=q.device, dtype=q.dtype)
    k[0, :, 0] = torch.arange(width, device=q.device) % 31
    k[1, ::3, 0] = torch.nan
    k[1, 1::3, 0] = torch.inf
    hi = (torch.arange(seq, device=q.device, dtype=torch.int32) + 1) // 4
    lo = torch.zeros_like(hi)
    lo[-3:] = hi[-3:] - torch.tensor([0, 7, 513], dtype=lo.dtype, device=q.device)
    actual = select_blocks(q, k, lo, hi, count)
    # The final chunk has two batches, a partial group of keys and rows with fewer than k visible blocks.
    rows = (1 << 26) // (batch * width)
    start = ((seq - 1) // rows) * rows
    scores = block_scores(q, k, lo, hi, start, seq - start, width)
    values, ids = scores.topk(count, dim=-1, sorted=False)
    torch.testing.assert_close(actual[:, start:], ids.int().masked_fill_(values.isneginf(), -1))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_block_expansion_matches_packed_layout():
    from d9d_kernel.qsa.routing import expand_block_tokens

    cu = torch.tensor([0, 5, 28, 37], device="cuda", dtype=torch.int32)
    layout = Microblocks.build(37, cu.device, VarlenMetadata(cu, 23))
    blocks = torch.randint(-1, layout.starts.numel(), (2, 37, 1024), device=cu.device, dtype=torch.int32)[..., ::2]
    actual = expand_block_tokens(blocks, layout.starts, layout.tail)
    starts = layout.starts[blocks.long().clamp_min(0)]
    members = starts.unsqueeze(-1) + torch.arange(4, device=cu.device, dtype=starts.dtype)
    members.masked_fill_(blocks.unsqueeze(-1) < 0, -1)
    expected = torch.cat((members.flatten(-2), layout.tail.expand(2, -1, -1)), dim=-1)
    torch.testing.assert_close(actual, expected)
