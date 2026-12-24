import copy

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import LightningIndexer, MultiHeadLatentSparseAttention, SharedMultiHeadLatentSparseAttention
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


class _SharedMLAPair(nn.Module):
    def __init__(self, *, top_k: int = 6, q_lora_rank: int | None = None, absorb: bool = False) -> None:
        super().__init__()
        self.producer = MultiHeadLatentSparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=1e-6,
            index_n_heads=8,
            index_head_dim=16,
            index_top_k=top_k,
            rope_style=RotaryEmbeddingStyle.HALF,
            absorb_kv_projection=absorb,
        )
        self.consumer = SharedMultiHeadLatentSparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=q_lora_rank,
            qk_down_norm_eps=1e-6,
            rope_style=RotaryEmbeddingStyle.HALF,
            absorb_kv_projection=absorb,
        )

    def reset_parameters(self) -> None:
        self.producer.reset_parameters()
        self.consumer.reset_parameters()

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        produced = checkpoint(
            self.producer, x, rope, return_indexer_loss=True, return_routing=True, use_reentrant=False
        )
        consumed = checkpoint(
            self.consumer,
            produced.output,
            rope,
            routing=produced.routing,
            return_indexer_loss=True,
            use_reentrant=False,
        )
        return consumed.output, (produced.indexer_loss + consumed.indexer_loss) / 2.0


def _consumer_reference(
    pair: _SharedMLAPair,
    x: torch.Tensor,
    y: torch.Tensor,
    rope: tuple[torch.Tensor, torch.Tensor],
    lengths: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep producer projections at the original precision so rounding cannot change the top-k cutoff.
    producer = pair.producer
    assert isinstance(producer.indexer, LightningIndexer)
    with torch.no_grad():
        latent = producer.projections(x, rope).query_latent
    queries, keys, weights = producer.indexer(x.detach(), latent.detach(), rope)
    dots = torch.einsum("bshd,btd->bsht", queries.float(), keys.float()) * keys.shape[-1] ** -0.5
    scores = (dots.relu() * weights.float().unsqueeze(-1)).sum(dim=2)

    causal = torch.block_diag(*(torch.ones(n, n, device=x.device) for n in lengths)).tril().bool()
    allowed = causal.unsqueeze(0)
    if producer.indexer.top_k < max(lengths):
        ranking = scores.detach().masked_fill(~allowed, -torch.inf)
        indices = ranking.topk(producer.indexer.top_k, sorted=False).indices
        allowed = allowed & torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)

    consumer = pair.consumer
    proj = consumer.projections(y, (rope[0].float(), rope[1].float()))
    logits = torch.einsum("bshd,bthd->bhst", proj.query, proj.key) * proj.query.shape[-1] ** -0.5
    probs = logits.masked_fill(~allowed[:, None], -torch.inf).softmax(dim=-1)
    out = consumer.o_proj(torch.einsum("bhst,bthd->bshd", probs, proj.value).flatten(2))

    target = probs.detach().mean(dim=1)
    log_probs = scores.masked_fill(~allowed, -torch.inf).log_softmax(dim=-1)
    kl = F.kl_div(log_probs.masked_fill(~allowed, 0.0), target, reduction="sum") / (x.shape[0] * x.shape[1])
    return out, kl


@pytest.mark.local
@pytest.mark.parametrize("top_k", [6, 32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("absorb", [False, True])
def test_shared_mla_routing_matches_reference(top_k: int, packed: bool, absorb: bool) -> None:
    dtype = torch.bfloat16
    pair = _SharedMLAPair(top_k=top_k, q_lora_rank=24, absorb=absorb).cuda().to(dtype)
    pair.reset_parameters()
    ref = copy.deepcopy(pair)
    ref.consumer.float()
    lengths = [10, 14] if packed else [24]
    batch = 1 if packed else 2
    seq = sum(lengths)
    x = torch.randn(batch, seq, 64, device="cuda", dtype=dtype, requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    y_ref = y.detach().float().requires_grad_()
    rope = _make_rope(batch, seq, 8, dtype)
    varlen = build_varlen(lengths, device="cuda") if packed else None

    produced = pair.producer(x, rope, varlen, return_indexer_loss=True, return_routing=True)
    assert produced.routing is not None
    assert produced.indexer_loss is not None
    assert produced.routing.indexer is pair.producer.indexer
    result = pair.consumer(y, rope, varlen, routing=produced.routing, return_indexer_loss=True)
    assert result.indexer_loss is not None
    # A consumer can use the same selection without contributing another loss.
    with torch.no_grad():
        attention_only = pair.consumer(y, rope, varlen, routing=produced.routing)
    assert attention_only.indexer_loss is None
    torch.testing.assert_close(attention_only.output, result.output)
    expected, expected_kl = _consumer_reference(ref, x, y_ref, rope, lengths)
    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(result.output.float(), expected, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(result.indexer_loss, expected_kl, atol=tol.atol, rtol=tol.rtol)

    # Only the consumer loss should reach the producer's indexer in this backward pass.
    result.indexer_loss.backward()
    expected_kl.backward()
    assert x.grad is None
    assert y.grad is None
    assert all(p.grad is None for p in pair.consumer.parameters())
    assert all(p.grad is None for p in pair.producer.projections.parameters())
    assert all(p.grad is None for p in pair.producer.o_proj.parameters())

    grad_out = torch.randn_like(result.output)
    result.output.backward(grad_out)
    expected.backward(grad_out.float())
    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(y.grad, y_ref.grad, tol=grad_tol, name="consumer input")
    ref_params = dict(ref.named_parameters())
    for name, param in pair.named_parameters():
        if name.startswith(("producer.projections.", "producer.o_proj.")):
            assert param.grad is None, name
            continue
        assert param.grad is not None, name
        assert ref_params[name].grad is not None, name
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=grad_tol, name=name)


@pytest.mark.local
@pytest.mark.parametrize("q_lora_rank", [None, 24])
def test_shared_mla_warmup_only_updates_producer_indexer(q_lora_rank: int | None) -> None:
    pair = _SharedMLAPair(q_lora_rank=q_lora_rank).cuda()
    pair.reset_parameters()
    x = torch.randn(1, 16, 64, device="cuda", requires_grad=True)
    y = torch.randn_like(x, requires_grad=True)
    rope = _make_rope(1, 16, 8, x.dtype)
    varlen = build_varlen([6, 10], device="cuda")
    producer_loss, routing = pair.producer.indexer_loss(x, rope, varlen, return_routing=True)
    assert routing.indexer is pair.producer.indexer
    consumer_loss = pair.consumer.indexer_loss(y, rope, varlen, routing=routing)
    (producer_loss + consumer_loss).backward()
    assert x.grad is None
    assert y.grad is None
    for name, param in pair.named_parameters():
        assert (param.grad is not None) == name.startswith("producer.indexer."), name

    with pytest.raises(ValueError, match="same warm-up mode"):
        pair.consumer(y, rope, varlen, routing=routing)


@pytest.mark.local
def test_shared_mla_inference_validates_routing() -> None:
    pair = _SharedMLAPair().cuda().to(torch.bfloat16)
    pair.reset_parameters()
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
    rope = _make_rope(1, 16, 8, x.dtype)
    varlen = build_varlen([10, 6], device="cuda")
    routing = pair.producer(x, rope, varlen, return_routing=True).routing
    assert routing is not None
    assert routing.state is None
    assert routing.indexer is None
    result = pair.consumer(x, rope, build_varlen([10, 6], device="cuda"), routing=routing)
    assert result.indexer_loss is None
    with pytest.raises(ValueError, match="boundaries"):
        pair.consumer(x, rope, build_varlen([6, 10], device="cuda"), routing=routing)
    with pytest.raises(ValueError, match="differentiable indexer state"):
        pair.consumer(x, rope, varlen, routing=routing, return_indexer_loss=True)
    with pytest.raises(ValueError, match="packed mode"):
        pair.consumer(x, rope, None, routing=routing)
    with pytest.raises(ValueError, match="routing shape"):
        pair.consumer(x[:, :8], (rope[0][:, :8], rope[1][:, :8]), varlen, routing=routing)


@pytest.mark.local
def test_shared_mla_checkpoint_matches_direct_backward() -> None:
    pair = _SharedMLAPair(q_lora_rank=24).cuda().to(torch.bfloat16)
    pair.reset_parameters()
    ref = copy.deepcopy(pair)
    x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    rope = _make_rope(1, 16, 8, x.dtype)
    output, loss = pair(x, rope)
    produced = ref.producer(x_ref, rope, return_indexer_loss=True, return_routing=True)
    consumed = ref.consumer(produced.output, rope, routing=produced.routing, return_indexer_loss=True)
    expected_loss = (produced.indexer_loss + consumed.indexer_loss) / 2
    torch.testing.assert_close(output, consumed.output)
    torch.testing.assert_close(loss, expected_loss)
    (output.float().mean() + loss).backward()
    (consumed.output.float().mean() + expected_loss).backward()
    tol = grad_tolerance_for(x.dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=tol, name="input")
    ref_params = dict(ref.named_parameters())
    for name, param in pair.named_parameters():
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=tol, name=name)


@pytest.mark.local
def test_shared_mla_rejects_invalid_head_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        SharedMultiHeadLatentSparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            qk_nope_head_dim=0,
            qk_rope_head_dim=0,
            v_head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=None,
            qk_down_norm_eps=1e-6,
            rope_style=RotaryEmbeddingStyle.HALF,
        )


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
