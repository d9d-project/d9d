import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DenseDomainConfig, DeviceMeshParameters
from d9d.nn.attention import CompressedSparseAttention, HierarchicalCompressedAttention, TokenCompressor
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


def _build_layer(
    *, top_k: int | None, window: int, dtype: torch.dtype
) -> CompressedSparseAttention | HierarchicalCompressedAttention:
    if top_k is None:
        layer = HierarchicalCompressedAttention(
            hidden_size=32,
            num_heads=4,
            head_dim=64,
            query_rank=32,
            output_groups=2,
            output_rank=16,
            window_size=window,
        )
    else:
        layer = CompressedSparseAttention(
            hidden_size=32,
            num_heads=4,
            head_dim=64,
            query_rank=32,
            output_groups=2,
            output_rank=16,
            window_size=window,
            # With very few heads, ReLU often ties several blocks at the top-k cutoff.
            index_n_heads=8,
            index_head_dim=16,
            index_top_k=top_k,
        )
    layer.cuda().to(dtype)
    layer.reset_parameters()
    return layer


def _rotate_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale_power: int = 0) -> torch.Tensor:
    width = cos.shape[-1]
    if x.ndim == 4:
        cos = cos[:, :, None]
        sin = sin[:, :, None]
    c = cos[..., 0::2].float()
    s = sin[..., 0::2].float()
    scale = torch.hypot(c, s).clamp_min(1e-12) ** (scale_power - 1)
    c = (c * scale).to(x.dtype)
    s = (s * scale).to(x.dtype)
    prefix, pairs = x[..., : x.shape[-1] - width], x[..., x.shape[-1] - width :]
    real, imag = pairs[..., 0::2], pairs[..., 1::2]
    rotated = torch.stack([real * c - imag * s, imag * c + real * s], dim=-1).flatten(-2)
    return torch.cat([prefix, rotated], dim=-1)


def _compress_ref(
    compressor: TokenCompressor,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    scale_power: int = 0,
) -> torch.Tensor:
    ratio = compressor.ratio
    dim = compressor.norm.weight.numel()
    values = (x @ compressor.values.weight.T).float()
    gates = (x @ compressor.gates.weight.T).float()
    summaries = []
    for start in range(0, x.shape[1] - ratio + 1, ratio):
        current = slice(start, start + ratio)
        window = values[:, current, -dim:]
        logits = gates[:, current, -dim:] + compressor.position_bias[:, -dim:]
        if ratio == 4 and start > 0:
            previous = slice(start - ratio, start)
            previous_logits = gates[:, previous, :dim] + compressor.position_bias[:, :dim]
            window = torch.cat([values[:, previous, :dim], window], dim=1)
            logits = torch.cat([previous_logits, logits], dim=1)
        summaries.append((window * logits.softmax(dim=1)).sum(dim=1))

    if not summaries:
        return x.new_empty((x.shape[0], 0, dim))
    pooled = torch.stack(summaries, dim=1).to(x.dtype)
    normalized = F.rms_norm(pooled.float(), (dim,), compressor.norm.weight.float(), eps=1e-6).to(x.dtype)
    positions = slice(0, len(summaries) * ratio, ratio)
    return _rotate_ref(normalized, cos[:, positions], sin[:, positions], scale_power)


def _index_scores_ref(
    layer: CompressedSparseAttention, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    indexer = layer.indexer
    dim = indexer.keys.norm.weight.numel()
    x = x.detach().to(indexer.query.weight.dtype)
    with torch.no_grad():
        latent = x @ layer.query_down.weight.to(x.dtype).T
        latent = F.rms_norm(latent.float(), (latent.shape[-1],), layer.query_norm.weight, eps=1e-6).to(x.dtype)
    queries = (latent @ indexer.query.weight.T).unflatten(-1, (-1, dim))
    queries = _rotate_ref(queries, cos, sin, scale_power=1)
    keys = _compress_ref(indexer.keys, x, cos, sin, scale_power=1)
    gates = (x @ indexer.gate.weight.T) * (queries.shape[2] * dim) ** -0.5
    dots = torch.einsum("bthd,bkd->bthk", queries.float(), keys.float())
    return (dots.relu() * gates.float().unsqueeze(-1)).sum(dim=2)


def _document_reference(
    layer: CompressedSparseAttention | HierarchicalCompressedAttention,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    eps = 1e-6
    ratio = layer.compressor.ratio
    dim = layer.kv_norm.weight.numel()
    batch, seq, _ = x.shape
    latent = F.rms_norm(
        x @ layer.query_down.weight.T,
        (layer.query_norm.weight.shape[0],),
        layer.query_norm.weight,
        eps,
    )
    q_up = (latent @ layer.query_up.weight.T).unflatten(-1, (-1, dim))
    q = _rotate_ref(F.rms_norm(q_up, (dim,), eps=eps), cos, sin, 2)
    local_normed = F.rms_norm(x @ layer.local_kv.weight.T, (dim,), layer.kv_norm.weight, eps)
    local = _rotate_ref(local_normed, cos, sin, 0)
    compressed = _compress_ref(layer.compressor, x, cos, sin)

    pos = torch.arange(seq, device=x.device)
    recent = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - window)
    comp_len = compressed.shape[1]
    complete = torch.arange(comp_len, device=x.device)[None, :] < (pos[:, None] + 1) // ratio

    selected_mask = complete.unsqueeze(0).expand(batch, -1, -1)
    scores = None
    if isinstance(layer, CompressedSparseAttention) and comp_len > 0:
        scores = _index_scores_ref(layer, x, cos, sin)
        if comp_len > layer.indexer.top_k:
            ranking = scores.detach().masked_fill(~selected_mask, -torch.inf)
            indices = ranking.topk(layer.indexer.top_k, sorted=False).indices
            selected_mask = selected_mask & torch.zeros_like(selected_mask).scatter_(-1, indices, True)

    kv = torch.cat([local, compressed], dim=1)
    allowed = torch.cat([recent.unsqueeze(0).expand(batch, -1, -1), selected_mask], dim=-1)
    logits = (torch.einsum("bthd,bkd->bthk", q, kv) * (dim**-0.5)).masked_fill(~allowed[:, :, None], -torch.inf)
    sinks = layer.sink.view(1, 1, -1, 1).expand(batch, seq, -1, 1)
    probs = torch.cat([logits, sinks], dim=-1).softmax(dim=-1)[..., :-1]
    y = _rotate_ref(torch.einsum("bthk,bkd->bthd", probs, kv), cos, -sin, 0)
    groups = y.flatten(2).unflatten(-1, (layer.output_down.shape[0], -1))
    out = torch.einsum("btgd,grd->btgr", groups, layer.output_down).flatten(2) @ layer.output_up.weight.T

    if scores is None:
        return out, x.new_zeros(())

    mass = probs.detach()[..., seq:].sum(dim=2)
    target = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    empty = ~selected_mask.any(dim=-1, keepdim=True)
    log_probs = scores.masked_fill(~selected_mask, -torch.inf).masked_fill(empty, 0.0).log_softmax(dim=-1)
    kl_sum = F.kl_div(log_probs.masked_fill(~selected_mask, 0.0), target, reduction="sum")
    return out, kl_sum


@pytest.mark.local
@pytest.mark.parametrize(
    ("lengths", "top_k", "window", "rope_scaling"),
    [
        pytest.param([9, 40], 16, 8, None, id="csa-dense-packed"),
        pytest.param([9, 40], 4, 8, None, id="csa-sparse-packed"),
        pytest.param([9, 40], 4, 0, None, id="csa-no-local-window"),
        pytest.param([9, 40], 4, 8, _YARN, id="csa-sparse-yarn"),
        pytest.param([40, 2 * 128 + 37], None, 8, None, id="hca-packed"),
    ],
)
def test_compressed_matches_reference(lengths: list[int], top_k: int | None, window: int, rope_scaling) -> None:
    dtype = torch.bfloat16
    layer = _build_layer(top_k=top_k, window=window, dtype=dtype)
    with torch.no_grad():
        layer.sink.normal_()
        layer.compressor.position_bias.normal_()
    ref = copy.deepcopy(layer).float()
    if isinstance(ref, CompressedSparseAttention):
        # Match rounding before ReLU and top-k, then evaluate scores and KL in fp32.
        ref.indexer.to(dtype)

    seq = sum(lengths)
    x = torch.randn(1, seq, 32, device="cuda", dtype=dtype, requires_grad=True)
    x_ref = x.detach().float().requires_grad_()
    cos, sin = prepare_rotary_cos_sin_emb(
        10000, 16, seq, torch.device("cuda"), dtype, RotaryEmbeddingStyle.INTERLEAVED, rope_scaling=rope_scaling
    )
    rope = (cos.unsqueeze(0), sin.unsqueeze(0))
    varlen = build_varlen(lengths, device="cuda")

    parts = []
    ref_kl = x_ref.new_zeros(())
    offset = 0
    for length in lengths:
        doc = slice(offset, offset + length)
        part, kl = _document_reference(ref, x_ref[:, doc], rope[0][:, doc].float(), rope[1][:, doc].float(), window)
        parts.append(part)
        ref_kl = ref_kl + kl
        offset += length
    ref_out = torch.cat(parts, dim=1)

    tol = sdpa_tolerance_for(dtype)
    if isinstance(layer, CompressedSparseAttention):
        result = layer(x, rope, varlen, return_indexer_loss=True)
        assert result.indexer_loss is not None
        out = result.output
        no_loss = layer(x, rope, varlen)
        assert no_loss.indexer_loss is None
        torch.testing.assert_close(out, no_loss.output)
        torch.testing.assert_close(result.indexer_loss, ref_kl / seq, atol=tol.atol, rtol=tol.rtol)
        result.indexer_loss.backward()
        assert x.grad is None
        assert all(p.grad is None for name, p in layer.named_parameters() if not name.startswith("indexer."))
        (ref_kl / seq).backward()
    else:
        out = layer(x, rope, varlen)

    torch.testing.assert_close(out.float(), ref_out, atol=tol.atol, rtol=tol.rtol)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    ref_out.backward(grad_out.float())

    grad_tol = grad_tolerance_for(dtype)
    assert_angle_and_norm_close(x.grad, x_ref.grad, tol=grad_tol, name="x.grad")
    ref_params = dict(ref.named_parameters())
    for name, param in layer.named_parameters():
        assert param.grad is not None, name
        assert ref_params[name].grad is not None, name
        assert_angle_and_norm_close(param.grad, ref_params[name].grad, tol=grad_tol, name=name)


@pytest.mark.local
@pytest.mark.parametrize(
    ("top_k", "lengths"),
    [pytest.param(4, [2, 3], id="csa"), pytest.param(None, [40, 100], id="hca")],
)
def test_short_documents_keep_zero_compressor_gradients(top_k: int | None, lengths: list[int]) -> None:
    layer = _build_layer(top_k=top_k, window=8, dtype=torch.float32)
    seq = sum(lengths)
    x = torch.randn(1, seq, 32, device="cuda", requires_grad=True)
    cos, sin = prepare_rotary_cos_sin_emb(
        10000, 16, seq, torch.device("cuda"), x.dtype, RotaryEmbeddingStyle.INTERLEAVED
    )
    rope = (cos.unsqueeze(0), sin.unsqueeze(0))
    varlen = build_varlen(lengths, device="cuda")

    if isinstance(layer, CompressedSparseAttention):
        result = layer(x, rope, varlen, return_indexer_loss=True)
        assert result.indexer_loss is not None
        assert torch.equal(result.indexer_loss, torch.zeros_like(result.indexer_loss))
        result.indexer_loss.backward()
        assert x.grad is None
        for name, param in layer.indexer.named_parameters():
            assert param.grad is not None, name
            assert torch.equal(param.grad, torch.zeros_like(param)), name
        out = result.output
    else:
        out = layer(x, rope, varlen)

    out.sum().backward()
    for name, param in layer.compressor.named_parameters():
        assert param.grad is not None, name
        assert torch.equal(param.grad, torch.zeros_like(param)), name


@pytest.mark.local
def test_compressed_validation_errors() -> None:
    with pytest.raises(ValueError, match="must divide"):
        CompressedSparseAttention(
            hidden_size=32, num_heads=4, head_dim=64, query_rank=32, output_groups=3, output_rank=16
        )
    with pytest.raises(ValueError, match="non-negative"):
        HierarchicalCompressedAttention(
            hidden_size=32, num_heads=4, head_dim=64, query_rank=32, output_groups=2, output_rank=16, window_size=-1
        )


@pytest.mark.distributed
@pytest.mark.parametrize("packed_lengths", [[12, 16, 20], [3] * 16], ids=["mixed", "no-summaries"])
def test_csa_sharded_uneven_documents(dist_ctx_factory, packed_lengths: list[int]) -> None:
    ctx = dist_ctx_factory(DeviceMeshParameters(data_parallel=8, dense=DenseDomainConfig(data_parallel_shard=4)))
    mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD]

    with torch_seed(42):
        ref = _build_layer(top_k=4, window=8, dtype=torch.bfloat16)
        sharded = _build_layer(top_k=4, window=8, dtype=torch.bfloat16)
        x = torch.randn(1, 48, 32, device="cuda", dtype=torch.bfloat16)
        cos, sin = prepare_rotary_cos_sin_emb(
            10000, 16, 48, torch.device("cuda"), torch.bfloat16, RotaryEmbeddingStyle.INTERLEAVED
        )
        rope = (cos.unsqueeze(0), sin.unsqueeze(0))

    parallelize_hsdp(sharded, mesh, shard_dim=DenseDim.DP_CP_SHARD)
    copy_params_local_to_dist(ref, sharded)

    # Odd ranks may have no complete summaries while even ranks select among twelve.
    lengths = packed_lengths if dist.get_rank() % 2 == 1 else [48]
    varlen = build_varlen(lengths, device="cuda")

    res_ref = ref(x, rope, varlen, return_indexer_loss=True)
    res_dist = sharded(x, rope, varlen, return_indexer_loss=True)
    assert res_ref.indexer_loss is not None
    assert res_dist.indexer_loss is not None

    (res_ref.output.float().mean() + res_ref.indexer_loss).backward()
    (res_dist.output.float().mean() + res_dist.indexer_loss).backward()

    for name, param in ref.named_parameters():
        assert param.grad is not None, name
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
    sync_grads_manually(sharded)
    check_grad_distance_all_local_dist(ref, sharded)
