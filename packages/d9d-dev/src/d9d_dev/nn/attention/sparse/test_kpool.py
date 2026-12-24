import copy

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import (
    KPoolIndexer,
    MultiHeadLatentSparseAttention,
    SharedMultiHeadLatentSparseAttention,
)
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.parallel import parallelize_hsdp

from d9d_dev.nn.helper import (
    build_varlen,
    check_grad_distance_all_local_dist,
    copy_params_local_to_dist,
    forward_tolerance_for,
    grad_tolerance_for,
    sdpa_tolerance_for,
    sync_grads_manually,
    torch_seed,
)
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.distributed import shard_batch_dim


def _make_rope(batch: int, seq: int, dim: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = prepare_rotary_cos_sin_emb(10000, dim, seq, torch.device("cuda"), dtype, RotaryEmbeddingStyle.HALF)
    return cos.unsqueeze(0).expand(batch, -1, -1).contiguous(), sin.unsqueeze(0).expand(batch, -1, -1).contiguous()


def _build_layer(
    *, absorb: bool = False, index_kpool: int = 4, q_lora_rank: int | None = 16
) -> MultiHeadLatentSparseAttention:
    layer = MultiHeadLatentSparseAttention(
        hidden_size=48,
        num_attention_heads=4,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        kv_lora_rank=16,
        q_lora_rank=q_lora_rank,
        qk_down_norm_eps=1e-6,
        index_n_heads=8,
        index_head_dim=16,
        index_top_k=8,
        rope_style=RotaryEmbeddingStyle.HALF,
        absorb_kv_projection=absorb,
        index_kpool=index_kpool,
    ).cuda()
    layer.reset_parameters()
    return layer


def _reference_scores(
    indexer: KPoolIndexer, x: torch.Tensor, latent: torch.Tensor, pools: torch.Tensor
) -> torch.Tensor:
    head_dim = indexer.k_proj.out_features
    queries = indexer.q_proj(latent).unflatten(-1, (-1, head_dim))
    keys = indexer.k_norm(indexer.k_proj(x)).to(queries.dtype)
    gates = indexer.pool_gate(x)[:, pools].float() + indexer.position_bias.float()
    pooled = (keys[:, pools].float() * gates.softmax(dim=2)).sum(dim=2).to(queries.dtype)
    weights = indexer.weights_proj(x) * queries.shape[2] ** -0.5
    with torch.autocast(x.device.type, enabled=False):
        dots = torch.einsum("bshd,bkd->bshk", queries.float(), pooled.float()) * head_dim**-0.5
        return (dots.relu() * weights.float().unsqueeze(-1)).sum(dim=2)


def _reference(
    layer: MultiHeadLatentSparseAttention,
    x: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
    *,
    warmup: bool,
    autocast: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Enumerate pools within each document independently of the routing implementation.
    batch, seq, _ = x.shape
    starts = []
    doc_starts = []
    offset = 0
    for length in lengths:
        starts.extend(range(offset, offset + length - 3, 4))
        doc_starts.extend([offset] * length)
        offset += length

    positions = torch.arange(seq, device=x.device)
    begin = torch.tensor(doc_starts, device=x.device)
    block_starts = torch.tensor(starts, device=x.device)
    pools = block_starts[:, None] + torch.arange(4, device=x.device)
    visible = (block_starts >= begin[:, None]) & (block_starts + 3 <= positions[:, None])
    selected = visible.expand(batch, -1, -1)

    # Match projection rounding at the top-k cutoff, then use dense fp32 attention.
    assert isinstance(layer.indexer, KPoolIndexer)
    with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        with torch.no_grad():
            latent = layer.projections(x.detach(), rope).query_latent
        scores = _reference_scores(layer.indexer, x.detach(), latent.detach(), pools)
    budget = layer.indexer.top_k // 4
    if not warmup and budget < len(starts):
        ranking = scores.detach().masked_fill(~selected, -torch.inf)
        picks = ranking.topk(budget, sorted=False).indices
        selected = selected & torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, picks, True)

    proj = layer.projections.float()(x.float(), (rope[0].float(), rope[1].float()))
    logits = torch.einsum("bshd,bthd->bhst", proj.query, proj.key) * proj.query.shape[-1] ** -0.5
    pool_mask = selected.repeat_interleave(4, dim=-1)
    teacher = logits.detach()[..., pools.flatten()].masked_fill(~pool_mask[:, None], -torch.inf)
    empty = ~selected.any(dim=-1, keepdim=True)
    probs = teacher.masked_fill(empty[:, None], 0.0).softmax(dim=-1).masked_fill(empty[:, None], 0.0)
    target = probs.unflatten(-1, (-1, 4)).sum(dim=-1).mean(dim=1)
    student = scores.masked_fill(~selected, -torch.inf).masked_fill(empty, 0.0)
    log_probs = student.log_softmax(dim=-1).masked_fill(~selected, 0.0)
    loss = F.kl_div(log_probs, target, reduction="sum") / (batch * seq)

    tail_start = begin + 4 * ((positions - begin + 1) // 4)
    tail = (positions >= tail_start[:, None]) & (positions <= positions[:, None])
    allowed = tail.expand(batch, -1, -1).clone()
    allowed[..., pools.flatten()] |= pool_mask
    attention = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(dim=-1)
    values = torch.einsum("bhst,bthd->bshd", attention, proj.value)
    return layer.o_proj.float()(values.flatten(2)), loss


@pytest.mark.local
@pytest.mark.parametrize(("warmup", "absorb"), [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("packed", [True, False])
def test_kpool_matches_reference(warmup: bool, absorb: bool, autocast: bool, packed: bool) -> None:
    dtype = torch.float32 if autocast else torch.bfloat16
    layer = _build_layer(absorb=absorb).to(dtype)
    assert isinstance(layer.indexer, KPoolIndexer)
    with torch.no_grad():
        layer.indexer.pool_gate.weight.normal_(std=0.1)
        layer.indexer.position_bias.normal_(std=0.1)
    ref = copy.deepcopy(layer)
    lengths = [7, 18] if packed else [25]
    batch = 1 if packed else 2
    x = torch.randn(batch, sum(lengths), 48, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    rope = _make_rope(batch, sum(lengths), 8, dtype)
    varlen = build_varlen(lengths, device="cuda") if packed else None

    with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        if warmup:
            loss = layer.indexer_loss(x, rope, varlen)
            output = None
        else:
            result = layer(x, rope, varlen, return_indexer_loss=True)
            output, loss = result.output, result.indexer_loss
            assert loss is not None

    expected, expected_loss = _reference(ref, x_ref, rope, lengths, warmup=warmup, autocast=autocast)
    loss_tol = forward_tolerance_for(torch.bfloat16)
    torch.testing.assert_close(loss, expected_loss, atol=loss_tol.atol, rtol=loss_tol.rtol)
    loss.backward()
    expected_loss.backward()
    assert x.grad is None
    assert all(p.grad is None for p in layer.projections.parameters())
    assert all(p.grad is None for p in layer.o_proj.parameters())

    grad_tol = grad_tolerance_for(torch.bfloat16)
    if output is not None:
        tol = sdpa_tolerance_for(torch.bfloat16)
        torch.testing.assert_close(output.float(), expected, atol=tol.atol, rtol=tol.rtol)
        grad_out = torch.randn_like(output)
        output.backward(grad_out)
        expected.backward(grad_out.float())
        assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="input")
    ref_params = dict(ref.named_parameters())
    for name, param in layer.named_parameters():
        if warmup and not name.startswith("indexer."):
            continue
        assert param.grad is not None, name
        assert ref_params[name].grad is not None, name
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=grad_tol, name=name)


@pytest.mark.local
def test_kpool_position_bias_selects_a_complete_block_within_the_document() -> None:
    indexer = KPoolIndexer(hidden_size=4, num_heads=1, head_dim=4, top_k=4, query_width=1).cuda()
    indexer.reset_parameters()
    with torch.no_grad():
        indexer.q_proj.weight.zero_()
        indexer.q_proj.weight[0, 0] = 1
        torch.nn.init.eye_(indexer.k_proj.weight)
        indexer.weights_proj.weight.zero_()
        indexer.weights_proj.weight[0, 2] = 1
        indexer.position_bias[0].fill_(4)
    # The block at 9 beats the block at 5 only when its first token gets extra weight.
    ranks = torch.tensor([8] * 5 + [1, 3, 3, 3] + [3, 1, 1, 1] + [2] * 4 + [9], device="cuda", dtype=torch.float32)
    ones = torch.ones_like(ranks)
    x = torch.stack((ranks, -ranks, ones, -ones), dim=-1).unsqueeze(0)
    rope = _make_rope(1, 18, 4, x.dtype)
    varlen = build_varlen([5, 13], device="cuda")
    route = indexer.route(x, ones.view(1, 18, 1), rope, varlen, need_state=False)
    assert route.state is None
    assert route.indices is not None
    expected = torch.tensor(
        [
            [-1, -1, -1, -1, 5, -1, -1],
            [5, 6, 7, 8, -1, -1, -1],
            [9, 10, 11, 12, -1, -1, -1],
            [9, 10, 11, 12, 17, -1, -1],
        ],
        dtype=torch.int32,
        device="cuda",
    )
    torch.testing.assert_close(route.indices[0, [5, 8, 12, 17]], expected)


@pytest.mark.local
@pytest.mark.parametrize("warmup", [False, True])
def test_kpool_short_documents_have_zero_loss_and_gradients(warmup: bool) -> None:
    layer = _build_layer(q_lora_rank=None).to(torch.bfloat16)
    lengths = [2, 2, 3]
    varlen = build_varlen(lengths, device="cuda")
    x = torch.randn(1, sum(lengths), 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rope = _make_rope(1, sum(lengths), 8, x.dtype)
    if warmup:
        loss = layer.indexer_loss(x, rope, varlen)
    else:
        result = layer(x, rope, varlen, return_indexer_loss=True)
        assert torch.isfinite(result.output).all()
        loss = result.indexer_loss
        assert loss is not None
    torch.testing.assert_close(loss, loss.new_zeros(()), atol=0, rtol=0)
    loss.backward()
    assert x.grad is None
    for name, param in layer.indexer.named_parameters():
        assert param.grad is not None, name
        assert torch.count_nonzero(param.grad) == 0, name


@pytest.mark.local
def test_kpool_consumer_loss_only_updates_producer_indexer() -> None:
    producer = _build_layer().to(torch.bfloat16)
    consumer = (
        SharedMultiHeadLatentSparseAttention(
            hidden_size=48,
            num_attention_heads=4,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_down_norm_eps=1e-6,
            rope_style=RotaryEmbeddingStyle.HALF,
        )
        .cuda()
        .to(torch.bfloat16)
    )
    consumer.reset_parameters()
    x = torch.randn(1, 20, 48, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rope = _make_rope(1, 20, 8, x.dtype)
    produced = producer(x, rope, return_indexer_loss=True, return_routing=True)
    assert produced.routing is not None
    result = consumer(produced.output, rope, routing=produced.routing, return_indexer_loss=True)
    assert result.indexer_loss is not None
    result.indexer_loss.backward()
    assert x.grad is None
    assert all(p.grad is None for p in consumer.parameters())
    assert all(p.grad is None for p in producer.projections.parameters())
    assert all(p.grad is None for p in producer.o_proj.parameters())
    for name, param in producer.indexer.named_parameters():
        assert param.grad is not None, name
        assert torch.count_nonzero(param.grad) > 0, name


@pytest.mark.local
def test_kpool_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        KPoolIndexer(hidden_size=32, num_heads=4, head_dim=16, top_k=6)
    with pytest.raises(ValueError, match="index_kpool"):
        _build_layer(index_kpool=2)


@pytest.mark.distributed
def test_kpool_sharded_training(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    with torch_seed(42):
        ref = _build_layer().to(torch.bfloat16)
        sharded = _build_layer().to(torch.bfloat16)
        x_global = torch.randn(8, 24, 48, device="cuda", dtype=torch.bfloat16)
        cos_g, sin_g = _make_rope(8, 24, 8, torch.bfloat16)

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()
    rope_local = (shard_batch_dim(cos_g, ctx), shard_batch_dim(sin_g, ctx))

    res_ref = ref(x_ref, (cos_g, sin_g), return_indexer_loss=True)
    res_local = sharded(x_local, rope_local, return_indexer_loss=True)
    assert res_ref.indexer_loss is not None
    assert res_local.indexer_loss is not None

    (res_ref.output.float().sum() / x_global.numel() + res_ref.indexer_loss).backward()
    (res_local.output.float().sum() / x_global.numel() + res_local.indexer_loss / 8.0).backward()

    torch.testing.assert_close(res_local.output, shard_batch_dim(res_ref.output, ctx))
    torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
