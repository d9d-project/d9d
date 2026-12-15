import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.parallel import parallelize_hsdp

from d9d_dev.nn.helper import (
    check_grad_distance_all_local_dist,
    copy_params_local_to_dist,
    sync_grads_manually,
    torch_seed,
)
from d9d_dev.nn.helper.distributed import shard_batch_dim


def _build_layer(kind: str) -> GroupedQuerySparseAttention | MultiHeadLatentSparseAttention:
    if kind == "gqa":
        layer = GroupedQuerySparseAttention(
            hidden_size=64,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=16,
            index_n_heads=4,
            index_head_dim=16,
            index_top_k=8,
            qk_norm_eps=1e-6,
            rope_style=RotaryEmbeddingStyle.HALF,
            rope_dim=8,
        )
    else:
        layer = MultiHeadLatentSparseAttention(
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
            index_top_k=8,
            rope_style=RotaryEmbeddingStyle.INTERLEAVED,
        )
    layer = layer.cuda().to(torch.bfloat16)
    layer.reset_parameters()
    return layer


@pytest.mark.distributed
@pytest.mark.parametrize("kind", ["gqa", "mla"])
@pytest.mark.parametrize("warmup", [False, True])
def test_dsa_sharded_training(dist_ctx_factory, kind: str, warmup: bool) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]
    style = RotaryEmbeddingStyle.HALF if kind == "gqa" else RotaryEmbeddingStyle.INTERLEAVED

    with torch_seed(42):
        ref = _build_layer(kind)
        sharded = _build_layer(kind)
        x_global = torch.randn(8, 24, 64, device="cuda", dtype=torch.bfloat16)
        cos, sin = prepare_rotary_cos_sin_emb(10000, 8, 24, torch.device("cuda"), torch.bfloat16, style)
        cos_global = cos.unsqueeze(0).expand(8, -1, -1).contiguous()
        sin_global = sin.unsqueeze(0).expand(8, -1, -1).contiguous()

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()
    rope_local = (shard_batch_dim(cos_global, ctx), shard_batch_dim(sin_global, ctx))

    if warmup:
        kl_ref = ref.indexer_loss(x_ref, (cos_global, sin_global))
        kl_local = sharded.indexer_loss(x_local, rope_local) / 8.0
        kl_ref.backward()
        kl_local.backward()
        sync_grads_manually(sharded.indexer)
    else:
        res_ref = ref(x_ref, (cos_global, sin_global), return_indexer_loss=True)
        res_local = sharded(x_local, rope_local, return_indexer_loss=True)
        assert res_ref.indexer_loss is not None
        assert res_local.indexer_loss is not None
        (res_ref.output.float().sum() / x_global.numel() + res_ref.indexer_loss).backward()
        (res_local.output.float().sum() / x_global.numel() + res_local.indexer_loss / 8.0).backward()
        torch.testing.assert_close(res_local.output, shard_batch_dim(res_ref.output, ctx))
        torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
        sync_grads_manually(sharded)

    check_grad_distance_all_local_dist(ref, sharded)
