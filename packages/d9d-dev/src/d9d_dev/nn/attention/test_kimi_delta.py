import copy
import itertools

import pytest
import torch
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.model_state.mapper.adapters import identity_mapper_from_module
from d9d.nn.attention.linear import KimiDeltaAttention
from d9d.parallel import parallelize_hsdp
from fla.ops.kda.naive import naive_recurrent_kda

from d9d_dev.nn.helper import (
    assert_mapped_gradients_close,
    build_varlen,
    check_grad_distance_all_local_dist,
    copy_params_local_to_dist,
    grad_tolerance_for,
    sync_grads_manually,
    torch_seed,
)
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.distributed import shard_batch_dim

_HIDDEN = 256
_NUM_HEADS = 4
_HEAD_DIM = 64
_CONV_SIZE = 4
_NORM_EPS = 1e-6


def _reference_kimi_delta(
    module: KimiDeltaAttention,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, seq_len, _ = hidden_states.shape
    x = hidden_states.float()
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(-1).float()

    qkv = F.linear(x, module.qkv_proj.weight.float())
    weight = module.qkv_conv1d.weight.float().unsqueeze(1)
    convolved = F.conv1d(F.pad(qkv.transpose(1, 2), (weight.size(2) - 1, 0)), weight, groups=weight.size(0))
    q, k, v = (
        part.reshape(batch, seq_len, _NUM_HEADS, _HEAD_DIM)
        for part in torch.split(F.silu(convolved.transpose(1, 2)), _NUM_HEADS * _HEAD_DIM, dim=-1)
    )
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)

    gate_raw = F.linear(F.linear(x, module.f_a_proj.weight.float()), module.f_b_proj.weight.float())
    gate = gate_raw.view(batch, seq_len, _NUM_HEADS, _HEAD_DIM)
    decay = -module.A_log.float().exp().view(1, 1, _NUM_HEADS, 1) * F.softplus(
        gate + module.dt_bias.float().view(1, 1, _NUM_HEADS, _HEAD_DIM)
    )
    beta = torch.sigmoid(F.linear(x, module.b_proj.weight.float()))

    out, _ = naive_recurrent_kda(q, k, v, decay, beta)
    out = F.rms_norm(out, (_HEAD_DIM,), module.out_norm.weight.float(), eps=_NORM_EPS)
    out = out.reshape(batch, seq_len, -1)
    out_gate = torch.sigmoid(F.linear(F.linear(x, module.g_a_proj.weight.float()), module.g_b_proj.weight.float()))
    return F.linear(out * out_gate, module.o_proj.weight.float())


def _build_layer(dtype: torch.dtype) -> KimiDeltaAttention:
    layer = (
        KimiDeltaAttention(
            hidden_size=_HIDDEN,
            num_heads=_NUM_HEADS,
            head_dim=_HEAD_DIM,
            norm_eps=_NORM_EPS,
            conv_size=_CONV_SIZE,
        )
        .cuda()
        .to(dtype)
    )
    layer.reset_parameters()
    return layer


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("mask_style", ["none", "ones", "padded"])
def test_matches_reference(dtype: torch.dtype, mask_style: str) -> None:
    layer = _build_layer(dtype)
    ref_layer = copy.deepcopy(layer).float()

    x = torch.randn(2, 96, _HIDDEN, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().float().requires_grad_()

    if mask_style == "none":
        mask = None
    elif mask_style == "ones":
        mask = torch.ones((2, 96), device="cuda", dtype=torch.bool)
    else:
        mask = torch.ones((2, 96), device="cuda", dtype=torch.bool)
        mask[0, :12] = False
        mask[1, 80:] = False

    out = layer(x, attention_mask=mask)
    ref_out = _reference_kimi_delta(ref_layer, x_ref, attention_mask=mask)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    ref_out.backward(grad_out.float())

    torch.testing.assert_close(out.float(), ref_out, atol=2e-2, rtol=2e-2)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tolerance_for(dtype))
    assert_mapped_gradients_close(
        from_module=ref_layer,
        to_module=layer,
        map_with=identity_mapper_from_module(layer),
    )


@pytest.mark.local
@pytest.mark.parametrize("segment_lengths", [[40, 24, 64], [1, 127], [128]])
def test_varlen_matches_separate_segments(segment_lengths: list[int]) -> None:
    dtype = torch.bfloat16
    module_concatenated = _build_layer(dtype)
    module_separate = copy.deepcopy(module_concatenated)

    hidden_states = torch.randn(1, sum(segment_lengths), _HIDDEN, device="cuda", dtype=dtype)
    grad_output = torch.randn_like(hidden_states)
    varlen = build_varlen(segment_lengths)
    bounds = varlen.cu_seqlens.tolist()

    inputs_concatenated = hidden_states.clone().requires_grad_(True)
    concatenated = module_concatenated(inputs_concatenated, varlen=varlen)
    concatenated.backward(grad_output)

    inputs_separate = hidden_states.clone().requires_grad_(True)
    separate = torch.cat(
        [module_separate(inputs_separate[:, start:end]) for start, end in itertools.pairwise(bounds)],
        dim=1,
    )
    separate.backward(grad_output)

    torch.testing.assert_close(concatenated, separate, atol=1e-2, rtol=1e-2)
    assert_angle_and_norm_close(inputs_concatenated.grad, inputs_separate.grad, tol=grad_tolerance_for(dtype))
    assert_mapped_gradients_close(
        from_module=module_concatenated,
        to_module=module_separate,
        map_with=identity_mapper_from_module(module_concatenated),
    )


@pytest.mark.local
def test_reset_parameters_keeps_dtype() -> None:
    module = _build_layer(torch.bfloat16)

    module.reset_parameters()

    assert {param.dtype for param in module.parameters()} == {torch.bfloat16}


@pytest.mark.local
@pytest.mark.parametrize(
    "kwargs",
    [
        {"hidden_size": 0},
        {"num_heads": 0},
        {"head_dim": -1},
        {"conv_size": 0},
    ],
)
def test_invalid_configuration(kwargs: dict[str, int]) -> None:
    base = {"hidden_size": 64, "num_heads": 2, "head_dim": 32, "conv_size": 4}
    with pytest.raises(ValueError, match="must be positive"):
        KimiDeltaAttention(**(base | kwargs))


@pytest.mark.distributed
def test_sharded_training(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    with torch_seed(42):
        ref = _build_layer(torch.bfloat16)
        sharded = _build_layer(torch.bfloat16)
        x_global = torch.randn(8, 64, _HIDDEN, device="cuda", dtype=torch.bfloat16)

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    x_ref = x_global.detach().requires_grad_()
    x_local = shard_batch_dim(x_global, ctx).detach().requires_grad_()

    out_ref = ref(x_ref)
    out_sharded = sharded(x_local)

    (out_ref.float().sum() / x_global.numel()).backward()
    (out_sharded.float().sum() / x_global.numel()).backward()

    torch.testing.assert_close(out_sharded, shard_batch_dim(out_ref, ctx))
    torch.testing.assert_close(x_local.grad, shard_batch_dim(x_ref.grad, ctx))
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
