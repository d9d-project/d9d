import copy

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import MultiHeadLatentSparseAttention, SharedMultiHeadLatentSparseAttention
from d9d.nn.attention.sparse.lightning_indexer import LightningIndexer
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.parallel import parallelize_hsdp
from torch import nn
from torch.utils.checkpoint import checkpoint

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
@pytest.mark.parametrize("top_k", [6, 32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("absorb", [False, True])
def test_shared_mla_routing_matches_reference(top_k: int, packed: bool, absorb: bool) -> None:
    dtype = torch.bfloat16
    with torch_seed(42):
        producer = (
            MultiHeadLatentSparseAttention(
                hidden_size=64,
                num_attention_heads=8,
                qk_nope_head_dim=16,
                qk_rope_head_dim=8,
                v_head_dim=16,
                kv_lora_rank=24,
                q_lora_rank=24,
                qk_down_norm_eps=1e-6,
                index_n_heads=4,
                index_head_dim=16,
                index_top_k=top_k,
                rope_style=RotaryEmbeddingStyle.HALF,
                absorb_kv_projection=absorb,
            )
            .cuda()
            .to(dtype)
        )
        consumer = (
            SharedMultiHeadLatentSparseAttention(
                hidden_size=64,
                num_attention_heads=8,
                qk_nope_head_dim=16,
                qk_rope_head_dim=8,
                v_head_dim=16,
                kv_lora_rank=24,
                q_lora_rank=24,
                qk_down_norm_eps=1e-6,
                rope_style=RotaryEmbeddingStyle.HALF,
                absorb_kv_projection=absorb,
            )
            .cuda()
            .to(dtype)
        )
        producer.reset_parameters()
        consumer.reset_parameters()
        prod_ref = copy.deepcopy(producer).float()
        cons_ref = copy.deepcopy(consumer).float()

        lengths = [10, 14] if packed else [24]
        batch = 1 if packed else 2
        seq = sum(lengths)
        x = torch.randn(batch, seq, 64, device="cuda", dtype=dtype, requires_grad=True)
        y = torch.randn(batch, seq, 64, device="cuda", dtype=dtype, requires_grad=True)
        rope = _make_rope(batch, seq, 8, dtype)
        varlen = build_varlen(lengths, device="cuda") if packed else None

    p_res = producer(x, rope, varlen, return_indexer_loss=True, return_routing=True)
    assert p_res.routing is not None
    assert p_res.indexer_loss is not None
    c_res = consumer(y, rope, varlen, routing=p_res.routing, return_indexer_loss=True)
    assert c_res.indexer_loss is not None

    # Reference computation on the consumer using the producer's selected keys & indexer.
    rope_ref = (rope[0].float(), rope[1].float())
    y_ref = y.detach().float().requires_grad_()
    pos = torch.arange(seq, device="cuda")
    allowed = pos[None, :] <= pos[:, None]
    if varlen is not None:
        seg = varlen.segment_ids(seq)
        allowed = allowed & (seg[None, :] == seg[:, None])
    if p_res.routing.indices is None:
        sel_mask = allowed.unsqueeze(0).expand(batch, -1, -1)
    else:
        ids = p_res.routing.indices
        valid = (ids >= 0) & (ids < seq)
        safe = ids.long().clamp(0, seq - 1)
        counts = torch.zeros((batch, seq, seq), device="cuda", dtype=torch.int32)
        counts.scatter_add_(-1, safe, valid.to(torch.int32))
        sel_mask = counts > 0

    c_proj = cons_ref.projections(y_ref, rope_ref, absorb=False)
    scale = c_proj.query.shape[-1] ** -0.5
    t_logits = (torch.einsum("bshd,bthd->bhst", c_proj.query, c_proj.key) * scale).masked_fill(
        ~sel_mask[:, None], -torch.inf
    )
    t_probs = t_logits.softmax(dim=-1)
    expected_out = cons_ref.o_proj(torch.einsum("bhst,bthd->bshd", t_probs, c_proj.value).flatten(2))

    with torch.no_grad():
        p_proj = prod_ref.projections(x.detach().float(), rope_ref, absorb=False)
    assert isinstance(prod_ref.indexer, LightningIndexer)
    iq, ik, iw = prod_ref.indexer(x.detach().float(), p_proj.query_latent.detach(), rope_ref)
    s_scores = (iw.unsqueeze(-1) * F.relu(torch.einsum("bshd,btd->bsht", iq, ik) * (ik.shape[-1] ** -0.5))).sum(dim=2)
    s_scores = s_scores.masked_fill(~sel_mask, -torch.inf)
    target = t_probs.detach().mean(dim=1)
    log_p = s_scores.log_softmax(dim=-1).masked_fill(target.eq(0), 0.0)
    expected_kl = (torch.special.xlogy(target, target) - target * log_p).sum() / (batch * seq)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(c_res.output.float(), expected_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(c_res.indexer_loss, expected_kl, atol=3e-2, rtol=3e-2)

    # Consumer KL gradients flow back into the producer's indexer.
    actual_idx_grads = torch.autograd.grad(c_res.indexer_loss, list(producer.indexer.parameters()))
    wanted_idx_grads = torch.autograd.grad(expected_kl, list(prod_ref.indexer.parameters()))
    grad_tol = grad_tolerance_for(dtype)
    for got, want in zip(actual_idx_grads, wanted_idx_grads, strict=True):
        assert_angle_and_norm_close(got, want, tol=grad_tol)


@pytest.mark.local
def test_shared_mla_warmup_and_validation() -> None:
    with torch_seed(9):
        producer = (
            MultiHeadLatentSparseAttention(64, 4, 16, 8, 16, 24, 24, 1e-6, 4, 16, 6, RotaryEmbeddingStyle.HALF)
            .cuda()
            .to(torch.bfloat16)
        )
        consumer = (
            SharedMultiHeadLatentSparseAttention(64, 4, 16, 8, 16, 24, 24, 1e-6, RotaryEmbeddingStyle.HALF)
            .cuda()
            .to(torch.bfloat16)
        )
        producer.reset_parameters()
        consumer.reset_parameters()
        x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        rope = _make_rope(1, 16, 8, torch.bfloat16)
        varlen = build_varlen([6, 10], device="cuda")

    # Dense warm-up sharing updates producer's indexer from both producer and consumer losses.
    kl0, warm_route = producer.indexer_loss(x, rope, varlen, return_routing=True)
    kl1 = consumer.indexer_loss(y, rope, varlen, routing=warm_route)
    (kl0 + kl1).backward()
    assert all(p.grad is not None for p in producer.indexer.parameters())
    assert all(p.grad is None for p in consumer.parameters())

    # Validation checks fail eagerly.
    with pytest.raises(ValueError, match="same warm-up mode"):
        consumer(y, rope, varlen, routing=warm_route)
    res_no_loss = producer(x, rope, varlen, return_indexer_loss=False, return_routing=True)
    assert res_no_loss.routing is not None
    with pytest.raises(ValueError, match="differentiable indexer state"):
        consumer(y, rope, varlen, routing=res_no_loss.routing, return_indexer_loss=True)
    with pytest.raises(ValueError, match="packed mode"):
        consumer(y, rope, None, routing=res_no_loss.routing)
    with pytest.raises(ValueError, match="routing shape"):
        consumer(y[:, :8], (rope[0][:, :8], rope[1][:, :8]), varlen, routing=res_no_loss.routing)


class _SharedMLAPair(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.producer = MultiHeadLatentSparseAttention(
            64, 4, 16, 8, 16, 24, None, 1e-6, 4, 16, 8, RotaryEmbeddingStyle.HALF
        )
        self.consumer = SharedMultiHeadLatentSparseAttention(
            64, 4, 16, 8, 16, 24, None, 1e-6, RotaryEmbeddingStyle.HALF
        )

    def reset_parameters(self) -> None:
        self.producer.reset_parameters()
        self.consumer.reset_parameters()

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        p_res = checkpoint(self.producer, x, rope, return_indexer_loss=True, return_routing=True, use_reentrant=False)
        c_res = checkpoint(
            self.consumer, p_res.output, rope, routing=p_res.routing, return_indexer_loss=True, use_reentrant=False
        )
        return c_res.output, (p_res.indexer_loss + c_res.indexer_loss) / 2.0


@pytest.mark.distributed
def test_checkpointed_shared_mla_hsdp(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    with torch_seed(17):
        ref = _SharedMLAPair().cuda().to(torch.bfloat16)
        ref.reset_parameters()
        sharded = _SharedMLAPair().cuda().to(torch.bfloat16)
        sharded.reset_parameters()
        x_global = torch.randn(8, 24, 64, device="cuda", dtype=torch.bfloat16)
        cos_g, sin_g = _make_rope(8, 24, 8, torch.bfloat16)

    parallelize_hsdp(sharded.producer, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    parallelize_hsdp(sharded.consumer, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()
    rope_local = (shard_batch_dim(cos_g, ctx), shard_batch_dim(sin_g, ctx))

    out_ref, kl_ref = ref(x_ref, (cos_g, sin_g))
    out_local, kl_local = sharded(x_local, rope_local)

    (out_ref.float().sum() / x_global.numel() + kl_ref).backward()
    (out_local.float().sum() / x_global.numel() + kl_local / 8.0).backward()

    torch.testing.assert_close(out_local, shard_batch_dim(out_ref, ctx))
    torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
