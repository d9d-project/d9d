import copy

import pytest
import torch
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


@pytest.mark.local
@pytest.mark.parametrize("warmup", [False, True])
@pytest.mark.parametrize("absorb", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_kpool_matches_reference(warmup: bool, absorb: bool, autocast: bool) -> None:
    if warmup and absorb:
        pytest.skip("Dense warm-up does not run absorbed sparse attention.")
    dtype = torch.float32 if autocast else torch.bfloat16
    with torch_seed(42):
        layer = (
            MultiHeadLatentSparseAttention(
                hidden_size=48,
                num_attention_heads=4,
                qk_nope_head_dim=8,
                qk_rope_head_dim=8,
                v_head_dim=8,
                kv_lora_rank=16,
                q_lora_rank=16,
                qk_down_norm_eps=1e-6,
                index_n_heads=4,
                index_head_dim=16,
                index_top_k=8,
                rope_style=RotaryEmbeddingStyle.HALF,
                absorb_kv_projection=absorb,
                index_kpool=4,
            )
            .cuda()
            .to(dtype)
        )
        layer.reset_parameters()
        with torch.no_grad():
            layer.indexer.pool_gate.weight.normal_(std=0.1)
            layer.indexer.position_bias.normal_(std=0.1)
        ref_layer = copy.deepcopy(layer).float()

        lengths = [7, 18]
        seq = sum(lengths)
        x = torch.randn(1, seq, 48, device="cuda", dtype=dtype, requires_grad=True)
        rope = _make_rope(1, seq, 8, dtype)
        varlen = build_varlen(lengths, device="cuda")

    with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        if warmup:
            kl, route = layer.indexer_loss(x, rope, varlen, return_routing=True)
            out = None
        else:
            res = layer(x, rope, varlen, return_indexer_loss=True, return_routing=True)
            out, kl, route = res.output, res.indexer_loss, res.routing
            assert kl is not None
            assert route is not None

    assert isinstance(ref_layer.indexer, KPoolIndexer)
    x_ref = x.detach().float().requires_grad_()
    rope_ref = (rope[0].float(), rope[1].float())
    proj_ref = ref_layer.projections(x_ref, rope_ref, absorb=False)
    scale = proj_ref.query.shape[-1] ** -0.5

    iq = ref_layer.indexer.q_proj(proj_ref.query_latent.detach()).view(seq, 4, 16)
    keys = ref_layer.indexer.k_norm(ref_layer.indexer.k_proj(x_ref.detach()))[0]
    gates = ref_layer.indexer.pool_gate(x_ref.detach())[0]
    w = ref_layer.indexer.weights_proj(x_ref.detach())[0] * (4**-0.5)
    tq, tk, tv = proj_ref.query[0], proj_ref.key[0], proj_ref.value[0]

    expected_kl = iq.flatten()[:0].sum()
    attn_mask = torch.zeros(seq, seq, device="cuda", dtype=torch.bool)
    for begin, end in ((0, 7), (7, 25)):
        for t in range(begin, end):
            closed = (t + 1 - begin) // 4
            first_tail = begin + closed * 4
            selected = list(range(first_tail, t + 1))
            if closed > 0:
                tokens = torch.arange(begin, first_tail, device="cuda").view(-1, 4)
                pooled = (keys[tokens] * (gates[tokens] + ref_layer.indexer.position_bias).softmax(dim=1)).sum(dim=1)
                scores = ((iq[t] @ pooled.T * (16**-0.5)).relu() * w[t, :, None]).sum(dim=0)
                if not warmup:
                    assert route.indices is not None
                    actual_ids = route.indices[0, t]
                    in_doc = (actual_ids >= begin) & (actual_ids < first_tail)
                    picks = ((actual_ids[in_doc] - begin) // 4).unique().long()
                    assert len(picks) == min(closed, 2)
                    scores, tokens = scores[picks], tokens[picks]
                selected += tokens.flatten().tolist()
                with torch.no_grad():
                    teacher = torch.einsum("hd,nmhd->hnm", tq[t].detach(), tk[tokens].detach()) * scale
                    target = teacher.flatten(1).softmax(dim=1).view_as(teacher).sum(dim=2).mean(dim=0)
                term = torch.special.xlogy(target, target) - target * scores.log_softmax(dim=0)
                expected_kl = expected_kl + term.sum()
            attn_mask[t, selected] = True
    expected_kl = expected_kl / seq

    precision = torch.bfloat16 if autocast else dtype
    torch.testing.assert_close(kl, expected_kl, atol=3e-2, rtol=3e-2)

    if not warmup:
        assert out is not None
        logits = (torch.einsum("thd,shd->hts", tq, tk) * scale).masked_fill(~attn_mask[None], -torch.inf)
        attn_ref = torch.einsum("hts,shd->thd", logits.softmax(dim=-1), tv).flatten(1).unsqueeze(0)
        expected_out = ref_layer.o_proj(attn_ref)
        tol = sdpa_tolerance_for(precision)
        torch.testing.assert_close(out.float(), expected_out, atol=tol.atol, rtol=tol.rtol)

    grad_tol = grad_tolerance_for(precision)
    idx_grads = torch.autograd.grad(kl, list(layer.indexer.parameters()))
    ref_grads = torch.autograd.grad(expected_kl, list(ref_layer.indexer.parameters()))
    for got, want in zip(idx_grads, ref_grads, strict=True):
        assert_angle_and_norm_close(got, want, tol=grad_tol)


@pytest.mark.local
def test_kpool_with_shared_consumer_and_short_docs() -> None:
    with torch_seed(13):
        producer = (
            MultiHeadLatentSparseAttention(
                48, 4, 8, 8, 8, 16, 16, 1e-6, 4, 16, 8, RotaryEmbeddingStyle.HALF, index_kpool=4
            )
            .cuda()
            .to(torch.bfloat16)
        )
        consumer = (
            SharedMultiHeadLatentSparseAttention(48, 4, 8, 8, 8, 16, 16, 1e-6, RotaryEmbeddingStyle.HALF)
            .cuda()
            .to(torch.bfloat16)
        )
        producer.reset_parameters()
        consumer.reset_parameters()
        x = torch.randn(1, 20, 48, device="cuda", dtype=torch.bfloat16)
        rope = _make_rope(1, 20, 8, torch.bfloat16)

    p_res = producer(x, rope, return_indexer_loss=True, return_routing=True)
    assert p_res.routing is not None
    assert p_res.indexer_loss is not None
    c_res = consumer(p_res.output, rope, routing=p_res.routing, return_indexer_loss=True)
    assert c_res.indexer_loss is not None
    (c_res.output.float().mean() + p_res.indexer_loss + c_res.indexer_loss).backward()
    assert all(p.grad is not None for p in producer.indexer.parameters())

    # Documents shorter than 4 tokens (zero complete pools) run cleanly without errors.
    short_x = torch.randn(1, 3, 48, device="cuda", dtype=torch.bfloat16)
    short_rope = _make_rope(1, 3, 8, torch.bfloat16)
    short_res = producer(short_x, short_rope, return_indexer_loss=True)
    assert short_res.output.shape == short_x.shape
    assert short_res.indexer_loss is not None
    assert short_res.indexer_loss.eq(0).item()


@pytest.mark.local
def test_kpool_validation_errors() -> None:
    with pytest.raises(ValueError, match="multiple of 4"):
        KPoolIndexer(32, 4, 16, top_k=6)
    with pytest.raises(ValueError, match="index_kpool"):
        MultiHeadLatentSparseAttention(
            32, 4, 8, 8, 8, 16, None, 1e-6, 4, 16, 8, RotaryEmbeddingStyle.HALF, index_kpool=2
        )


@pytest.mark.distributed
def test_kpool_sharded_training(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    def _build() -> MultiHeadLatentSparseAttention:
        layer = (
            MultiHeadLatentSparseAttention(
                64, 8, 16, 8, 16, 24, 24, 1e-6, 4, 16, 8, RotaryEmbeddingStyle.HALF, index_kpool=4
            )
            .cuda()
            .to(torch.bfloat16)
        )
        layer.reset_parameters()
        return layer

    with torch_seed(42):
        ref = _build()
        sharded = _build()
        x_global = torch.randn(8, 24, 64, device="cuda", dtype=torch.bfloat16)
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
