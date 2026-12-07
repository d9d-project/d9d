"""Eager reference of DeepSeek-V4 compressed attention, built from the weights of a layer."""

import torch
from d9d.nn.attention import CompressedSparseAttention


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale_power: int = 0) -> torch.Tensor:
    """Rotates the trailing interleaved pairs of ``x`` by the RoPE angles.

    ``cos`` and ``sin`` carry the YaRN attention scale ``m``. The pairs are rotated purely and multiplied by
    ``m ** scale_power``. A negative angle is a negative ``sin``. Shape of ``x``: ``(batch, seq_len, head_dim)`` or
    ``(batch, seq_len, num_heads, head_dim)``.
    """
    width = cos.size(-1)
    if x.ndim == 4:
        cos, sin = cos[:, :, None], sin[:, :, None]
    cos, sin = cos[..., 0::2], sin[..., 0::2]
    scale = (cos.square() + sin.square()).sqrt()
    cos, sin = cos / scale * scale**scale_power, sin / scale * scale**scale_power
    rest, pairs = x[..., : x.size(-1) - width], x[..., x.size(-1) - width :]
    real, imag = pairs[..., 0::2], pairs[..., 1::2]
    rotated = torch.stack((real * cos - imag * sin, imag * cos + real * sin), -1).flatten(-2)
    return torch.cat((rest, rotated), -1)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x = x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    return x if weight is None else x * weight


def _compress(
    compressor: torch.nn.Module,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    scale_power: int = 0,
) -> torch.Tensor:
    """Pools each completed window of ``ratio`` tokens into one row.

    Every channel takes a softmax over the tokens of its window by gate plus position bias. With ratio 4, a row
    pools eight tokens: the first half of the channels of the previous window and the second half of its own. The
    row is normalized and rotated at the position of the first token of its window.

    Returns:
        The pooled rows. Shape: ``(batch, seq_len // ratio, head_dim)``.
    """
    ratio = compressor.ratio
    rows = x.size(1) // ratio
    tokens = x[:, : rows * ratio]
    values = (tokens @ compressor.values.weight.T).unflatten(1, (rows, ratio))
    gates = (tokens @ compressor.gates.weight.T).unflatten(1, (rows, ratio)) + compressor.position_bias
    if ratio == 4:
        previous_values, values = values.chunk(2, -1)
        previous_gates, gates = gates.chunk(2, -1)
        # The first window has no previous one.
        missing = torch.full_like(previous_gates[:, :1], -torch.inf)
        values = torch.cat(
            (torch.cat((torch.zeros_like(previous_values[:, :1]), previous_values[:, :-1]), 1), values), 2
        )
        gates = torch.cat((torch.cat((missing, previous_gates[:, :-1]), 1), gates), 2)
    pooled = (values * gates.softmax(2)).sum(2)
    pooled = _rms_norm(pooled, compressor.norm.weight, eps)
    return _rotate(pooled, cos[:, : rows * ratio : ratio], sin[:, : rows * ratio : ratio], scale_power)


def _document(
    layer: CompressedSparseAttention, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the output and the summed indexer KL of one document."""
    eps, ratio, window, dim = layer._eps, layer._ratio, layer._window, layer._head_dim
    seq = x.size(1)
    latent = _rms_norm(x @ layer.query_down.weight.T, layer.query_norm.weight, eps)
    # The YaRN scale is a temperature of the logits: the queries take its square, the shared keys and values none.
    q = _rotate(_rms_norm((latent @ layer.query_up.weight.T).unflatten(-1, (-1, dim)), None, eps), cos, sin, 2)
    local = _rotate(_rms_norm(x @ layer.local_kv.weight.T, layer.kv_norm.weight, eps), cos, sin)
    compressed = _compress(layer.compressor, x, cos, sin, eps)

    # A query sees the last ``window`` tokens and every compressed row whose window it has completed.
    positions = torch.arange(seq, device=x.device)
    recent = (positions[None, :] <= positions[:, None]) & (positions[None, :] > positions[:, None] - window)
    complete = torch.arange(compressed.size(1), device=x.device)[None, :] < (positions[:, None] + 1) // ratio
    kv = torch.cat((local, compressed), 1)
    logits = torch.einsum("bthd,bkd->bthk", q, kv) * dim**-0.5
    logits = logits.masked_fill(~torch.cat((recent, complete), 1)[None, :, None], -torch.inf)
    sinks = layer.sink[None, None, :, None].expand(*logits.shape[:3], 1)
    probs = torch.cat((logits, sinks), -1).softmax(-1)[..., :-1]
    y = _rotate(torch.einsum("bthk,bkd->bthd", probs, kv), cos, -sin)
    groups = y.flatten(2).unflatten(-1, (layer._groups, -1))
    out = torch.einsum("btgd,grd->btgr", groups, layer.output_down).flatten(2) @ layer.output_up.weight.T

    indexer = layer.indexer
    if indexer is None or not compressed.size(1):
        return out, x.new_zeros(())
    # The teacher is the attention mass of each compressed row, summed over heads and normalized over the rows.
    with torch.no_grad():
        mass = probs.detach()[..., seq:].sum(2)
        target = mass / mass.sum(-1, keepdim=True).clamp_min(1e-30)
    x, latent = x.detach(), latent.detach()
    # The indexer keeps the scaled rotation on both sides, like attention logits elsewhere in d9d.
    index_q = _rotate((latent @ indexer.query.weight.T).unflatten(-1, (-1, indexer.dim)), cos, sin, 1)
    index_k = _compress(indexer.keys, x, cos, sin, eps, scale_power=1)
    gates = (x @ indexer.gate.weight.T) * (index_q.size(2) * indexer.dim) ** -0.5
    scores = (torch.einsum("bthd,bkd->bthk", index_q, index_k).relu() * gates[..., None]).sum(2)
    # The first queries have no completed row and contribute zero.
    empty = ~complete.any(-1, keepdim=True)
    log_p = scores.masked_fill(~complete, -torch.inf).masked_fill(empty, 0.0).log_softmax(-1)
    kl = torch.special.xlogy(target, target) - target * log_p.masked_fill(target == 0, 0.0)
    return out, kl.sum()


def compressed_reference(
    layer: CompressedSparseAttention, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], lengths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the output of a packed row and the mean indexer KL over its queries.

    Every compressed row is visible to the queries that completed it, so the indexer budget must cover the
    compressed rows of each document.
    """
    outputs, kl, start = [], x.new_zeros(()), 0
    for length in lengths:
        rows = slice(start, start + length)
        out, part = _document(layer, x[:, rows], rope[0][:, rows], rope[1][:, rows])
        outputs.append(out)
        kl = kl + part
        start += length
    return torch.cat(outputs, 1), kl / x.shape[:2].numel()
