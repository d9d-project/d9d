import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import CompressedSparseAttention, HierarchicalCompressedAttention
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d.nn.positional.rope_scaling import YarnRopeScaling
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

_YARN = YarnRopeScaling(factor=16, beta_fast=32, beta_slow=1, original_max_position_embeddings=16)


def _rotate_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale_power: int = 0) -> torch.Tensor:
    width = cos.shape[-1]
    if x.ndim == 4:
        cos = cos[:, :, None]
        sin = sin[:, :, None]
    c = cos[..., 0::2].float()
    s = sin[..., 0::2].float()
    sc = torch.hypot(c, s).clamp_min(1e-12)
    c = (c / sc) * (sc**scale_power)
    s = (s / sc) * (sc**scale_power)
    prefix, pairs = x[..., : x.shape[-1] - width], x[..., x.shape[-1] - width :]
    real, imag = pairs[..., 0::2], pairs[..., 1::2]
    rotated = torch.stack([real * c - imag * s, imag * c + real * s], dim=-1).flatten(-2)
    return torch.cat([prefix, rotated], dim=-1)


def _compress_ref(
    compressor,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    scale_power: int = 0,
) -> torch.Tensor:
    ratio = compressor.ratio
    rows = x.shape[1] // ratio
    if rows == 0:
        return x.new_empty((x.shape[0], 0, compressor._head_dim))
    used = rows * ratio
    tokens = x[:, :used]
    vals = (tokens @ compressor.values.weight.T).unflatten(1, (rows, ratio))
    gates = (tokens @ compressor.gates.weight.T).unflatten(1, (rows, ratio)) + compressor.position_bias
    if compressor._overlap:
        pv, vals = vals.chunk(2, dim=-1)
        pg, gates = gates.chunk(2, dim=-1)
        vals = torch.cat([torch.cat([torch.zeros_like(pv[:, :1]), pv[:, :-1]], dim=1), vals], dim=2)
        gates = torch.cat([torch.cat([torch.full_like(pg[:, :1], -torch.inf), pg[:, :-1]], dim=1), gates], dim=2)
    pooled = (vals * gates.softmax(dim=2)).sum(dim=2)
    pooled = F.rms_norm(pooled, (pooled.shape[-1],), compressor.norm.weight, eps=eps)
    return _rotate_ref(pooled, cos[:, :used:ratio], sin[:, :used:ratio], scale_power)


def _csa_or_hca_doc_ref(
    layer: CompressedSparseAttention | HierarchicalCompressedAttention,
    fp32_layer: CompressedSparseAttention | HierarchicalCompressedAttention,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    eps, ratio, window, dim = fp32_layer._eps, fp32_layer._ratio, fp32_layer._window, fp32_layer._head_dim
    batch, seq, _ = x.shape
    latent = F.rms_norm(
        x @ fp32_layer.query_down.weight.T,
        (fp32_layer.query_norm.weight.shape[0],),
        fp32_layer.query_norm.weight,
        eps,
    )
    q_up = (latent @ fp32_layer.query_up.weight.T).unflatten(-1, (-1, dim))
    q = _rotate_ref(F.rms_norm(q_up, (dim,), eps=eps), cos, sin, 2)
    local_normed = F.rms_norm(x @ fp32_layer.local_kv.weight.T, (dim,), fp32_layer.kv_norm.weight, eps)
    local = _rotate_ref(local_normed, cos, sin, 0)
    compressed = _compress_ref(fp32_layer.compressor, x, cos, sin, eps, 0)

    pos = torch.arange(seq, device=x.device)
    recent = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
    comp_len = compressed.shape[1]
    complete = torch.arange(comp_len, device=x.device)[None, :] < (pos[:, None] + 1) // ratio

    selected_mask = complete.unsqueeze(0).expand(batch, -1, -1)
    if isinstance(fp32_layer, CompressedSparseAttention) and comp_len > fp32_layer.indexer.top_k:
        assert isinstance(layer, CompressedSparseAttention)
        with torch.no_grad():
            dtype = layer.indexer.query.weight.dtype
            x_low = x.detach().to(dtype)
            lat_low = layer.query_norm(layer.query_down(x_low))
            qi_s, g_s, kv_s, kg_s = layer.indexer.project(x_low, lat_low, cos.to(dtype), sin.to(dtype))
            ki_s = layer.indexer.keys.compress_segments(kv_s, kg_s, cos.to(dtype), sin.to(dtype), [0, seq])[0].to(
                qi_s.dtype
            )
            dots_s = torch.einsum("bthd,bkd->bthk", qi_s.float(), ki_s.float())
            sc = (F.relu(dots_s) * g_s.float().unsqueeze(-1)).sum(dim=2)
            sc = sc.masked_fill(~complete.unsqueeze(0), -torch.inf)
            vals, ids = sc.topk(fp32_layer.indexer.top_k, dim=-1)
            selected_mask = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, ids, ~vals.isneginf())

    kv = torch.cat([local, compressed], dim=1)
    allowed = torch.cat([recent.unsqueeze(0).expand(batch, -1, -1), selected_mask], dim=-1)
    logits = (torch.einsum("bthd,bkd->bthk", q, kv) * (dim**-0.5)).masked_fill(~allowed[:, :, None], -torch.inf)
    sinks = fp32_layer.sink.view(1, 1, -1, 1).expand(batch, seq, -1, 1)
    probs = torch.cat([logits, sinks], dim=-1).softmax(dim=-1)[..., :-1]
    y = _rotate_ref(torch.einsum("bthk,bkd->bthd", probs, kv), cos, -sin, 0)
    groups = y.flatten(2).unflatten(-1, (fp32_layer._groups, -1))
    out = torch.einsum("btgd,grd->btgr", groups, fp32_layer.output_down).flatten(2) @ fp32_layer.output_up.weight.T

    if not isinstance(fp32_layer, CompressedSparseAttention) or comp_len == 0:
        return out, torch.zeros((), device=x.device, dtype=torch.float32)

    with torch.no_grad():
        mass = probs.detach()[..., seq:].sum(dim=2)
        target = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    idx = fp32_layer.indexer
    qi = _rotate_ref((latent.detach() @ idx.query.weight.T).unflatten(-1, (-1, idx._head_dim)), cos, sin, 1)
    ki = _compress_ref(idx.keys, x.detach(), cos, sin, eps, 1)
    gates = (x.detach() @ idx.gate.weight.T) * ((qi.shape[2] * idx._head_dim) ** -0.5)
    scores = (F.relu(torch.einsum("bthd,bkd->bthk", qi, ki)) * gates.unsqueeze(-1)).sum(dim=2)
    empty = ~selected_mask.any(dim=-1, keepdim=True)
    log_p = scores.masked_fill(~selected_mask, -torch.inf).masked_fill(empty, 0.0).log_softmax(dim=-1)
    kl_sum = (torch.special.xlogy(target, target) - target * log_p.masked_fill(target.eq(0), 0.0)).sum()
    return out, kl_sum


@pytest.mark.local
@pytest.mark.parametrize(
    ("lengths", "top_k", "window", "rope_scaling"),
    [
        pytest.param([9, 40], 16, 8, None, id="csa-dense-packed"),
        pytest.param([9, 40], 4, 8, None, id="csa-sparse-packed"),
        pytest.param([9, 40], 4, 8, _YARN, id="csa-sparse-yarn"),
    ],
)
def test_csa_matches_reference(lengths: list[int], top_k: int, window: int, rope_scaling) -> None:
    dtype = torch.bfloat16
    with torch_seed(42):
        layer = (
            CompressedSparseAttention(
                hidden_size=32,
                num_heads=4,
                head_dim=64,
                query_rank=32,
                output_groups=2,
                output_rank=16,
                window_size=window,
                index_n_heads=2,
                index_head_dim=16,
                index_top_k=top_k,
            )
            .cuda()
            .to(dtype)
        )
        layer.reset_parameters()
        with torch.no_grad():
            layer.sink.normal_()
            layer.compressor.position_bias.normal_()
        fp32_layer = copy.deepcopy(layer).float()

        seq = sum(lengths)
        x = torch.randn(1, seq, 32, device="cuda", dtype=dtype, requires_grad=True)
        x_ref = x.detach().float().requires_grad_()
        cos, sin = prepare_rotary_cos_sin_emb(
            10000, 16, seq, torch.device("cuda"), dtype, RotaryEmbeddingStyle.INTERLEAVED, rope_scaling=rope_scaling
        )
        rope = (cos.unsqueeze(0), sin.unsqueeze(0))
        varlen = build_varlen(lengths, device="cuda")

    res = layer(x, rope, varlen, return_indexer_loss=True)
    assert res.indexer_loss is not None
    res_no_loss = layer(x, rope, varlen, return_indexer_loss=False)
    assert res_no_loss.indexer_loss is None
    torch.testing.assert_close(res.output, res_no_loss.output)

    parts, kl_total, offset = [], torch.zeros((), device="cuda"), 0
    for length in lengths:
        sl = slice(offset, offset + length)
        part_out, part_kl = _csa_or_hca_doc_ref(
            layer, fp32_layer, x_ref[:, sl], rope[0][:, sl].float(), rope[1][:, sl].float()
        )
        parts.append(part_out)
        kl_total = kl_total + part_kl
        offset += length
    ref_out = torch.cat(parts, dim=1)
    ref_kl = kl_total / seq

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(res.output.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    torch.testing.assert_close(res.indexer_loss, ref_kl, atol=3e-2, rtol=3e-2)

    grad_out = torch.randn_like(res.output)
    ((res.output.float() * grad_out.float()).sum() + res.indexer_loss).backward()
    ((ref_out * grad_out.float()).sum() + ref_kl).backward()

    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    for (name, p), (_, p_ref) in zip(layer.named_parameters(), fp32_layer.named_parameters(), strict=True):
        assert p.grad is not None
        assert p_ref.grad is not None
        assert_angle_and_norm_close(p.grad, p_ref.grad, tol=grad_tol, name=name)


@pytest.mark.local
def test_hca_matches_reference() -> None:
    dtype = torch.bfloat16
    lengths = [40, 2 * 128 + 37]
    seq = sum(lengths)
    with torch_seed(7):
        layer = (
            HierarchicalCompressedAttention(
                hidden_size=32,
                num_heads=4,
                head_dim=64,
                query_rank=32,
                output_groups=2,
                output_rank=16,
                window_size=8,
            )
            .cuda()
            .to(dtype)
        )
        layer.reset_parameters()
        with torch.no_grad():
            layer.sink.normal_()
            layer.compressor.position_bias.normal_()
        fp32_layer = copy.deepcopy(layer).float()
        x = torch.randn(1, seq, 32, device="cuda", dtype=dtype, requires_grad=True)
        x_ref = x.detach().float().requires_grad_()
        cos, sin = prepare_rotary_cos_sin_emb(
            10000, 16, seq, torch.device("cuda"), dtype, RotaryEmbeddingStyle.INTERLEAVED
        )
        rope = (cos.unsqueeze(0), sin.unsqueeze(0))
        varlen = build_varlen(lengths, device="cuda")

    out = layer(x, rope, varlen)
    parts, offset = [], 0
    for length in lengths:
        sl = slice(offset, offset + length)
        part_out, _ = _csa_or_hca_doc_ref(
            layer, fp32_layer, x_ref[:, sl], rope[0][:, sl].float(), rope[1][:, sl].float()
        )
        parts.append(part_out)
        offset += length
    ref_out = torch.cat(parts, dim=1)

    tol = sdpa_tolerance_for(dtype)
    torch.testing.assert_close(out.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    ref_out.backward(grad_out.float())
    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")


@pytest.mark.local
def test_compressed_validation_errors() -> None:
    with pytest.raises(ValueError, match="must divide"):
        CompressedSparseAttention(32, 4, 64, 32, 3, 16)
    with pytest.raises(ValueError, match="non-negative"):
        HierarchicalCompressedAttention(32, 4, 64, 32, 2, 16, window_size=-1)


@pytest.mark.distributed
def test_csa_sharded_uneven_documents(dist_ctx_factory) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    def _build() -> CompressedSparseAttention:
        layer = (
            CompressedSparseAttention(
                hidden_size=32,
                num_heads=4,
                head_dim=64,
                query_rank=32,
                output_groups=2,
                output_rank=16,
                window_size=8,
                index_n_heads=2,
                index_head_dim=16,
                index_top_k=4,
            )
            .cuda()
            .to(torch.bfloat16)
        )
        layer.reset_parameters()
        return layer

    with torch_seed(42):
        ref = _build()
        sharded = _build()
        x = torch.randn(1, 48, 32, device="cuda", dtype=torch.bfloat16)
        cos, sin = prepare_rotary_cos_sin_emb(
            10000, 16, 48, torch.device("cuda"), torch.bfloat16, RotaryEmbeddingStyle.INTERLEAVED
        )
        rope = (cos.unsqueeze(0), sin.unsqueeze(0))

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    # Ranks have different packed document counts; outer projections still run identically across ranks.
    lengths = [12, 16, 20] if dist.get_rank() % 2 == 1 else [48]
    varlen = build_varlen(lengths, device="cuda")

    res_ref = ref(x, rope, varlen, return_indexer_loss=True)
    res_dist = sharded(x, rope, varlen, return_indexer_loss=True)
    assert res_ref.indexer_loss is not None
    assert res_dist.indexer_loss is not None

    (res_ref.output.float().mean() + res_ref.indexer_loss).backward()
    (res_dist.output.float().mean() + res_dist.indexer_loss).backward()

    for p in ref.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
