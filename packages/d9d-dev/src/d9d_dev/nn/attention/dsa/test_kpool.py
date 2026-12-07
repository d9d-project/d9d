import pytest
import torch
from d9d.nn.attention import MultiHeadLatentSparseAttention, VarlenMetadata
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from torch.testing import assert_close


@pytest.mark.local
@pytest.mark.parametrize("warmup", [False, True])
def test_pool_routing_and_kl(warmup: bool) -> None:
    torch.manual_seed(9)
    layer = MultiHeadLatentSparseAttention(
        32, 2, 8, 8, 8, 16, 8, 1e-6, 2, 8, 8, RotaryEmbeddingStyle.HALF, EagerSdpaBackendConfig(), index_kpool=4
    )
    layer.reset_parameters()
    x = torch.randn(1, 25, 32, requires_grad=True)
    rope = (torch.ones(1, 25, 8), torch.zeros(1, 25, 8))
    pack = VarlenMetadata(torch.tensor([0, 7, 25], dtype=torch.int32), 18)
    result, route = layer(x, rope, pack, return_indexer_loss=True, indexer_warmup=warmup, return_routing=True)
    kl = result if warmup else result[1]
    indexer = layer.indexer
    q_proj = layer.attention.q_proj
    q = indexer.q_proj(q_proj.norm(q_proj.down_proj(x)).detach()).view(25, 2, 8)
    keys = indexer.k_norm(indexer.k_proj(x.detach()))[0]
    gates = indexer.pool_gate(x.detach())[0]
    w = indexer.weights_proj(x.detach())[0] / 2**0.5
    tq, tk, _ = layer.attention.project_query_key_value(x.detach(), rope)
    expected = q.flatten()[:0].sum()
    attention_mask = torch.zeros(25, 25, dtype=torch.bool)
    for begin, end in ((0, 7), (7, 25)):
        for t in range(begin, end):
            closed = (t + 1 - begin) // 4
            first_tail = begin + closed * 4
            selected = list(range(first_tail, t + 1))
            if closed:
                tokens = torch.arange(begin, first_tail).view(-1, 4)
                pooled = (keys[tokens] * (gates[tokens] + indexer.position_bias).softmax(1)).sum(1)
                scores = ((q[t] @ pooled.T / 8**0.5).relu() * w[t, :, None]).sum(0)
                if not warmup:
                    actual = route.indices[0, t]
                    picks = ((actual[(actual >= begin) & (actual < first_tail)] - begin) // 4).unique().long()
                    assert len(picks) == min(closed, 2)
                    assert_close(scores[picks].sort().values, scores.topk(len(picks)).values.sort().values)
                    scores, tokens = scores[picks], tokens[picks]
                selected += tokens.flatten().tolist()
                with torch.no_grad():
                    teacher = torch.einsum("hd,nmhd->hnm", tq[0, t], tk[0, tokens]) * layer.attention.scaling
                    target = teacher.flatten(1).softmax(1).view_as(teacher).sum(2).mean(0)
                expected += (torch.special.xlogy(target, target) - target * scores.log_softmax(0)).sum()
            attention_mask[t, selected] = True
            if not warmup:
                ids = route.indices[0, t]
                assert sorted(ids[ids >= 0].tolist()) == sorted(selected)
    if not warmup:
        assert_close(result[0], layer.attention(x, rope, attention_mask=attention_mask))
    expected = expected / 25
    assert_close(kl, expected, atol=1e-6, rtol=1e-5)
    params = tuple(indexer.parameters())
    for actual, ref in zip(torch.autograd.grad(kl, params), torch.autograd.grad(expected, params), strict=True):
        assert_close(actual, ref, atol=1e-6, rtol=2e-5)


@pytest.mark.local
@pytest.mark.parametrize("seq", [85, 16384])
def test_streamed_pool_kl_matches_cpu_gradients(seq: int) -> None:
    from d9d.nn.attention.dsa.kpool import PoolSelection, pool_kl
    from d9d.nn.attention.qsa.routing import Microblocks

    torch.manual_seed(9)
    pack = VarlenMetadata(torch.tensor([0, 5, seq], dtype=torch.int32), seq - 5)
    layout = Microblocks.build(seq, torch.device("cpu"), pack)
    cpu = tuple(
        torch.randn(shape).bfloat16().float().requires_grad_()
        for shape in ((1, seq, 4, 32), (1, seq // 4, 32), (1, seq, 4))
    )
    tq, tk = (torch.randn(1, seq, 8, 32).bfloat16().float() for _ in range(2))
    # Retain up to four complete pools per query, including empty rows at each document start.
    blocks = layout.hi[:, None] - torch.arange(1, 5, dtype=torch.int32)
    blocks = blocks.masked_fill(blocks < layout.lo[:, None], -1).unsqueeze(0)
    loss = pool_kl(cpu, PoolSelection(layout, blocks), tq, tk, 0.2)
    gpu = tuple(
        t.detach().to("cuda", torch.bfloat16 if i < 2 else torch.float32).requires_grad_() for i, t in enumerate(cpu)
    )
    pack.cu_seqlens = pack.cu_seqlens.cuda()
    layout = Microblocks.build(seq, torch.device("cuda"), pack)
    actual = pool_kl(gpu, PoolSelection(layout, blocks.cuda()), tq.cuda().bfloat16(), tk.cuda().bfloat16(), 0.2)
    assert_close(actual.cpu(), loss, atol=2e-5, rtol=0.005)
    for grad, ref in zip(torch.autograd.grad(actual, gpu), torch.autograd.grad(loss, cpu), strict=True):
        assert (grad.cpu().float() - ref).norm() < 0.012 * ref.norm()
