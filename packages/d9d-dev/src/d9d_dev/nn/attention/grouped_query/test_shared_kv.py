import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import GroupedQueryAttention, KeyValueStates, SharedKeyValueAttention
from d9d.nn.attention.sdpa import AttentionWindow
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingApplicator, RotaryEmbeddingStyle
from d9d.parallel import parallelize_hsdp
from torch import nn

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

_HIDDEN = 64
_NUM_HEADS = 4
_NUM_KV_HEADS = 2
_HEAD_DIM = 16


def _make_rope(
    batch: int,
    seq_len: int,
    dim: int,
    style: RotaryEmbeddingStyle,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = torch.randn(batch, seq_len, dim // 2, device=device, dtype=torch.float32)
    if style == RotaryEmbeddingStyle.HALF:
        angles = torch.cat([half, half], dim=-1)
    else:
        angles = half.repeat_interleave(2, dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _reference_consumer(
    consumer: SharedKeyValueAttention,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    kv: KeyValueStates,
    segment_lengths: list[int],
    window: int | None,
) -> torch.Tensor:
    batch, seq_len, _ = hidden_states.shape
    q = consumer.q_proj(hidden_states).view(batch, seq_len, _NUM_HEADS, _HEAD_DIM)
    if consumer.q_norm is not None:
        q = consumer.q_norm(q)
    cos, sin = (t.to(q.dtype) for t in position_embeddings)
    if consumer._rope_dim is not None:
        q_r, q_n = q.split([consumer._rope_dim, _HEAD_DIM - consumer._rope_dim], dim=-1)
        q = torch.cat([consumer.rope.rotate(q_r, cos, sin), q_n], dim=-1)
    else:
        q = consumer.rope.rotate(q, cos, sin)

    doc_ids = torch.cat([torch.full((n,), idx, device=q.device) for idx, n in enumerate(segment_lengths)])
    pos = torch.arange(seq_len, device=q.device)
    allowed = (pos <= pos[:, None]) & (doc_ids[:, None] == doc_ids[None, :])
    if window is not None:
        allowed &= pos >= pos[:, None] - window

    attn = (
        F.scaled_dot_product_attention(
            q.float().transpose(1, 2),
            kv.key.float().transpose(1, 2),
            kv.value.float().transpose(1, 2),
            attn_mask=allowed,
            enable_gqa=True,
        )
        .transpose(1, 2)
        .reshape(batch, seq_len, -1)
        .to(q.dtype)
    )
    if consumer.gate_proj is not None:
        attn = attn * torch.sigmoid(consumer.gate_proj(hidden_states))
    return consumer.o_proj(attn)


@pytest.mark.local
@pytest.mark.parametrize("style", [RotaryEmbeddingStyle.HALF, RotaryEmbeddingStyle.INTERLEAVED])
def test_rotary_applicator_rotate_matches_forward_and_handles_empty(style: RotaryEmbeddingStyle) -> None:
    applicator = RotaryEmbeddingApplicator(style=style)
    q = torch.randn(2, 7, 4, 8)
    k = torch.randn(2, 7, 2, 8)
    cos, sin = _make_rope(2, 7, 8, style, "cpu", torch.float32)

    q_fwd, k_fwd = applicator(q, k, cos, sin)
    torch.testing.assert_close(applicator.rotate(q, cos, sin), q_fwd)
    torch.testing.assert_close(applicator.rotate(k, cos, sin), k_fwd)

    empty_q = torch.empty(2, 0, 4, 8)
    empty_cos = torch.empty(2, 0, 8)
    empty_sin = torch.empty(2, 0, 8)
    assert applicator.rotate(empty_q, empty_cos, empty_sin).shape == (2, 0, 4, 8)


@pytest.mark.local
@pytest.mark.parametrize("window", [None, 2])
@pytest.mark.parametrize("rope_dim", [None, 8])
@pytest.mark.parametrize("enable_output_gate", [False, True])
@pytest.mark.parametrize("qk_norm_eps", [1e-6, None])
def test_shared_kv_matches_dense_multi_consumer(
    window: int | None,
    rope_dim: int | None,
    enable_output_gate: bool,
    qk_norm_eps: float | None,
) -> None:
    dtype = torch.bfloat16
    device = "cuda"
    with torch_seed(42):
        producer = GroupedQueryAttention(
            hidden_size=_HIDDEN,
            num_attention_heads=_NUM_HEADS,
            num_key_value_heads=_NUM_KV_HEADS,
            head_dim=_HEAD_DIM,
            qk_norm_eps=qk_norm_eps,
            window=AttentionWindow(window, 0),
            rope_style=RotaryEmbeddingStyle.HALF,
            rope_dim=rope_dim,
            enable_output_gate=enable_output_gate,
        ).to(device=device, dtype=dtype)
        producer.reset_parameters()

        consumers = [
            SharedKeyValueAttention(
                hidden_size=_HIDDEN,
                num_attention_heads=_NUM_HEADS,
                head_dim=_HEAD_DIM,
                qk_norm_eps=qk_norm_eps,
                window=AttentionWindow(window, 0),
                rope_style=RotaryEmbeddingStyle.HALF,
                rope_dim=rope_dim,
                enable_output_gate=enable_output_gate,
            ).to(device=device, dtype=dtype)
            for _ in range(2)
        ]
        for consumer in consumers:
            consumer.reset_parameters()

        segment_lengths = [11, 17]
        seq_len = sum(segment_lengths)
        x0 = torch.randn(1, seq_len, _HIDDEN, device=device, dtype=dtype, requires_grad=True)
        x1 = torch.randn(1, seq_len, _HIDDEN, device=device, dtype=dtype, requires_grad=True)
        x2 = torch.randn(1, seq_len, _HIDDEN, device=device, dtype=dtype, requires_grad=True)
        rope = _make_rope(1, seq_len, rope_dim or _HEAD_DIM, RotaryEmbeddingStyle.HALF, device, dtype)
        varlen = build_varlen(segment_lengths, device=device)

    out0, kv = producer(x0, rope, varlen, return_kv=True)
    out1 = consumers[0](x1, rope, varlen, shared_kv=kv)
    out2 = consumers[1](x2, rope, varlen, shared_kv=kv)

    ref1 = _reference_consumer(consumers[0], x1, rope, kv, segment_lengths, window)
    ref2 = _reference_consumer(consumers[1], x2, rope, kv, segment_lengths, window)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(out1, ref1, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(out2, ref2, atol=tol.atol, rtol=tol.rtol)

    grad_w = torch.randn_like(out0)
    watched = [x0, x1, x2, producer.k_proj.weight, producer.v_proj.weight, consumers[0].o_proj.weight]
    if producer.k_norm is not None:
        watched.append(producer.k_norm.weight)

    actual_grads = torch.autograd.grad(((out0 + out1 + out2) * grad_w).sum(), watched, retain_graph=True)
    ref_grads = torch.autograd.grad(((out0 + ref1 + ref2) * grad_w).sum(), watched)
    grad_tol = grad_tolerance_for(dtype)
    for actual, expected in zip(actual_grads, ref_grads, strict=True):
        assert_angle_and_norm_close(actual, expected, tol=grad_tol)


@pytest.mark.local
def test_shared_kv_validation_errors() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        SharedKeyValueAttention(0, 4, 8, None, AttentionWindow(None, 0), RotaryEmbeddingStyle.HALF)
    with pytest.raises(ValueError, match="rope_dim"):
        SharedKeyValueAttention(32, 4, 8, None, AttentionWindow(None, 0), RotaryEmbeddingStyle.HALF, rope_dim=12)

    consumer = SharedKeyValueAttention(
        hidden_size=32,
        num_attention_heads=4,
        head_dim=8,
        qk_norm_eps=None,
        window=AttentionWindow(None, 0),
        rope_style=RotaryEmbeddingStyle.HALF,
        sdpa_backend=EagerSdpaBackendConfig(),
    )
    consumer.reset_parameters()
    x = torch.randn(1, 6, 32)
    rope = _make_rope(1, 6, 8, RotaryEmbeddingStyle.HALF, "cpu", torch.float32)

    with pytest.raises(ValueError, match="4D tensors"):
        consumer(x, rope, None, KeyValueStates(torch.randn(1, 6, 8), torch.randn(1, 6, 8)))
    with pytest.raises(ValueError, match="identical shapes"):
        consumer(x, rope, None, KeyValueStates(torch.randn(1, 6, 2, 8), torch.randn(1, 6, 1, 8)))
    with pytest.raises(ValueError, match="incompatible with query shape"):
        consumer(x, rope, None, KeyValueStates(torch.randn(1, 5, 2, 8), torch.randn(1, 5, 2, 8)))
    with pytest.raises(ValueError, match="positive multiple"):
        consumer(x, rope, None, KeyValueStates(torch.randn(1, 6, 3, 8), torch.randn(1, 6, 3, 8)))
    with pytest.raises(ValueError, match="dtypes"):
        bf16_kv = KeyValueStates(
            torch.randn(1, 6, 2, 8, dtype=torch.bfloat16),
            torch.randn(1, 6, 2, 8, dtype=torch.bfloat16),
        )
        consumer(x, rope, None, bf16_kv)


class _SharedKVBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.producer = GroupedQueryAttention(
            hidden_size=_HIDDEN,
            num_attention_heads=_NUM_HEADS,
            num_key_value_heads=_NUM_KV_HEADS,
            head_dim=_HEAD_DIM,
            qk_norm_eps=1e-6,
            window=AttentionWindow(None, 0),
            rope_style=RotaryEmbeddingStyle.HALF,
        )
        self.consumer = SharedKeyValueAttention(
            hidden_size=_HIDDEN,
            num_attention_heads=_NUM_HEADS,
            head_dim=_HEAD_DIM,
            qk_norm_eps=1e-6,
            window=AttentionWindow(None, 0),
            rope_style=RotaryEmbeddingStyle.HALF,
        )

    def reset_parameters(self) -> None:
        self.producer.reset_parameters()
        self.consumer.reset_parameters()

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        out, kv = self.producer(hidden_states, position_embeddings, None, return_kv=True)
        return out + self.consumer(hidden_states + out, position_embeddings, None, shared_kv=kv)


@pytest.mark.distributed
def test_sharded_training(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    with torch_seed(42):
        ref = _SharedKVBlock().cuda().to(torch.bfloat16)
        ref.reset_parameters()
        sharded = _SharedKVBlock().cuda().to(torch.bfloat16)
        sharded.reset_parameters()
        x_global = torch.randn(8, 32, _HIDDEN, device="cuda", dtype=torch.bfloat16)
        cos_global, sin_global = _make_rope(8, 32, _HEAD_DIM, RotaryEmbeddingStyle.HALF, "cuda", torch.bfloat16)

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()
    rope_local = (shard_batch_dim(cos_global, ctx), shard_batch_dim(sin_global, ctx))

    out_ref = ref(x_ref, (cos_global, sin_global))
    out_sharded = sharded(x_local, rope_local)

    (out_ref.float().sum() / x_global.numel()).backward()
    (out_sharded.float().sum() / x_global.numel()).backward()

    torch.testing.assert_close(out_sharded, shard_batch_dim(out_ref, ctx))
    torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
