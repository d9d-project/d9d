import pytest
import torch
from d9d.nn.attention import MultiHeadLatentSparseAttention, VarlenMetadata
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from torch.testing import assert_close

from d9d_dev.nn.attention.dsa import reference_impl as ref
from d9d_dev.nn.helper import grad_tolerance_for, kl_tolerance_for
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close


@pytest.mark.local
@pytest.mark.parametrize("warmup", [False, True])
def test_pool_routing_and_kl(warmup: bool) -> None:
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
        assert_close(result[0], layer.attention(x, rope, None, attention_mask=attention_mask))
    expected = expected / 25
    assert_close(kl, expected, atol=1e-6, rtol=1e-5)
    params = tuple(indexer.parameters())
    for actual, wanted in zip(torch.autograd.grad(kl, params), torch.autograd.grad(expected, params), strict=True):
        assert_close(actual, wanted, atol=1e-6, rtol=2e-5)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "seq"),
    [
        pytest.param("cpu", torch.float32, 85, id="cpu"),
        pytest.param("cuda", torch.bfloat16, 85, id="cuda"),
        # Long rows stream the teacher logits chunk by chunk into the fused KL.
        pytest.param("cuda", torch.bfloat16, 16384, id="cuda-long"),
    ],
)
def test_pool_kl(device, dtype, seq) -> None:
    from d9d.nn.attention.dsa.kpool import PoolSelection, pool_kl
    from d9d.nn.attention.selected import Microblocks

    pack = VarlenMetadata(torch.tensor([0, 5, seq], dtype=torch.int32, device=device), seq - 5)
    layout = Microblocks.build(seq, torch.device(device), pack)
    projections = tuple(
        torch.randn(shape, device=device, dtype=dtype if i < 2 else torch.float32, requires_grad=True)
        for i, shape in enumerate(((1, seq, 4, 32), (1, seq // 4, 32), (1, seq, 4)))
    )
    teacher_q, teacher_k = (torch.randn(1, seq, 8, 32, device=device, dtype=dtype) for _ in range(2))
    # Up to four complete pools per query, and none at the start of each document.
    blocks = layout.hi[:, None] - torch.arange(1, 5, dtype=torch.int32, device=device)
    blocks = blocks.masked_fill(blocks < layout.lo[:, None], -1).unsqueeze(0)

    actual = pool_kl(projections, PoolSelection(layout, blocks), teacher_q, teacher_k, 0.2)
    references = tuple(t.detach().float().cpu().requires_grad_() for t in projections)
    cpu = (blocks.cpu(), layout.starts.cpu(), teacher_q.float().cpu(), teacher_k.float().cpu())
    expected = ref.pool_kl(*references, *cpu, 0.2)
    kl_tolerance = kl_tolerance_for(dtype)
    assert_close(actual.cpu(), expected, atol=kl_tolerance.atol, rtol=kl_tolerance.rtol)
    tolerance = grad_tolerance_for(dtype)
    for got, want in zip(
        torch.autograd.grad(actual, projections), torch.autograd.grad(expected, references), strict=True
    ):
        assert_angle_and_norm_close(got.cpu(), want, tolerance)
