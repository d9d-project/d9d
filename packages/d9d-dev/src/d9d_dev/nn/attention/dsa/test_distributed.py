import copy

import pytest
import torch
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.parallel import parallelize_hsdp
from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method

from d9d_dev.nn.helper import check_grad_distance_all_local_dist, sync_grads_manually, torch_seed


@pytest.mark.distributed
@pytest.mark.parametrize("kind", ["gqa", "mla", "kpool"])
@pytest.mark.parametrize("shards", [4, 8])
def test_sharded_training(kind, shards, dist_ctx_factory):
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=shards)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]
    with torch_seed(42):
        args = {
            "hidden_size": 64,
            "num_attention_heads": 8,
            "index_n_heads": 4,
            "index_head_dim": 16,
            "index_top_k": 8,
            "rope_style": RotaryEmbeddingStyle.HALF,
        }
        if kind == "gqa":
            ref = GroupedQuerySparseAttention(**args, num_key_value_heads=2, head_dim=16, qk_norm_eps=None)
        else:
            ref = MultiHeadLatentSparseAttention(
                **args,
                qk_nope_head_dim=16,
                qk_rope_head_dim=16,
                v_head_dim=16,
                kv_lora_rank=32,
                q_lora_rank=16 if kind == "kpool" else None,
                index_kpool=4 if kind == "kpool" else 1,
                qk_down_norm_eps=1e-6,
            )
        ref = ref.cuda().bfloat16()
        ref.reset_parameters()
        sharded = copy.deepcopy(ref)
        x = torch.randn(2, 32, 64, device="cuda", dtype=torch.bfloat16)
        phase = torch.randn(2, 32, 16, device="cuda", dtype=x.dtype)
        rope = (phase.cos(), phase.sin())

    if shards == 8:
        for part, method in ((sharded.indexer, "project"), (sharded.attention, "project_query_key_value")):
            fully_shard(part, mesh=mesh[DenseDim.DP_CP_SHARD])
            if part is sharded.attention or kind != "kpool":
                register_fsdp_forward_method(part, method)
        if kind == "kpool":
            register_fsdp_forward_method(sharded.attention, "project_query_latent")
    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)

    def train(layer, divisor):
        inputs = x.detach().requires_grad_()
        warmup = layer.indexer_loss(inputs, rope)
        (warmup / divisor).backward()
        output, aux = layer(inputs, rope, return_indexer_loss=True)
        ((output.float().mean() + aux) / divisor).backward()
        return output.detach(), warmup.detach(), aux.detach(), inputs.grad * divisor

    # d9d HSDP sums data-parallel gradients; native child FSDP averages them.
    divisor = 1 if shards == 8 else 8
    torch.testing.assert_close(train(sharded, divisor), train(ref, 1))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)


@pytest.mark.distributed
def test_checkpointed_index_share_between_sharded_layers(dist_ctx_factory):
    from torch.utils.checkpoint import checkpoint

    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=8)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_CP_SHARD]
    with torch_seed(17):
        layers = (
            torch.nn.ModuleList(
                [
                    MultiHeadLatentSparseAttention(
                        64, 4, 16, 16, 16, 32, None, 1e-6, 2, 16, 8, RotaryEmbeddingStyle.HALF, reuse_indices=shared
                    )
                    for shared in (False, True)
                ]
            )
            .cuda()
            .bfloat16()
        )
        for layer in layers:
            layer.reset_parameters()
        sharded = copy.deepcopy(layers)
        x = torch.randn(1, 32, 64, device="cuda", dtype=torch.bfloat16)
        phase = torch.randn(1, 32, 16, device="cuda", dtype=x.dtype)
        rope = phase.cos(), phase.sin()
    for layer in sharded:
        fully_shard(layer, mesh=mesh)

    def train(group):
        inputs = x.detach().requires_grad_()
        (h, first), route = checkpoint(
            group[0], inputs, rope, return_routing=True, return_indexer_loss=True, use_reentrant=False
        )
        out, second = checkpoint(group[1], h, rope, routing=route, return_indexer_loss=True, use_reentrant=False)
        (out.float().mean() + (first + second) / 2).backward()
        return out.detach(), first.detach(), second.detach(), inputs.grad

    torch.testing.assert_close(train(sharded), train(layers))
    check_grad_distance_all_local_dist(layers, sharded)
