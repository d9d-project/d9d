"""Pure PyTorch fp32 reference implementations of the sparse attention kernels."""

import math

import torch
import torch.nn.functional as F


def _expand_kv_indices(indices: torch.Tensor, kv_heads: int) -> torch.Tensor:
    if indices.ndim == 3:
        return indices.unsqueeze(2).expand(-1, -1, kv_heads, -1)
    return indices


def indexed_attention_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    v_head_dim = v.shape[-1]
    count = indices.shape[-1]
    actual_scale = head_dim**-0.5 if scale is None else scale

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        return torch.zeros((batch, seq_q, heads, v_head_dim), device=q.device, dtype=q.dtype)

    idx = _expand_kv_indices(indices, kv_heads)
    valid = (idx >= 0) & (idx < seq_k)
    safe = idx.long().clamp(0, seq_k - 1)
    group = heads // kv_heads

    q_f = q.float().view(batch, seq_q, kv_heads, group, head_dim)
    k_f = k.float()
    v_f = v.float()

    b_idx = torch.arange(batch, device=q.device)[:, None, None, None]
    h_idx = torch.arange(kv_heads, device=q.device)[None, None, :, None]
    k_sel = k_f[b_idx, safe, h_idx]
    v_sel = v_f[b_idx, safe, h_idx]

    logits = torch.einsum("bqkgd,bqkcd->bqkgc", q_f, k_sel) * actual_scale
    logits = logits.masked_fill(~valid.unsqueeze(3), -torch.inf)
    has_any = valid.any(dim=-1, keepdim=True).unsqueeze(3)
    probs = torch.where(has_any, torch.softmax(logits.masked_fill(~has_any, 0.0), dim=-1), 0.0)
    out = torch.einsum("bqkgc,bqkcv->bqkgv", probs, v_sel)
    return out.reshape(batch, seq_q, heads, v_head_dim).to(q.dtype)


def selected_dots_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    batch, seq_q, heads, head_dim = q.shape
    _, seq_k, kv_heads, _ = k.shape
    count = indices.shape[-1]

    if batch == 0 or seq_q == 0 or seq_k == 0 or count == 0:
        return torch.zeros((batch, seq_q, heads, count), device=q.device, dtype=torch.float32)

    idx = _expand_kv_indices(indices, kv_heads)
    valid = (idx >= 0) & (idx < seq_k)
    safe = idx.long().clamp(0, seq_k - 1)
    group = heads // kv_heads

    q_f = q.float().view(batch, seq_q, kv_heads, group, head_dim)
    b_idx = torch.arange(batch, device=q.device)[:, None, None, None]
    h_idx = torch.arange(kv_heads, device=q.device)[None, None, :, None]
    k_sel = k.float()[b_idx, safe, h_idx]
    dots = torch.einsum("bqkgd,bqkcd->bqkgc", q_f, k_sel)
    return dots.masked_fill(~valid.unsqueeze(3), 0.0).reshape(batch, seq_q, heads, count)


def compressed_attention_torch(
    q: torch.Tensor,
    local_kv: torch.Tensor,
    compressed_kv: torch.Tensor,
    sink: torch.Tensor,
    *,
    window: int,
    ratio: int,
    indices: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    batch, seq_len, heads, head_dim = q.shape
    comp_len = compressed_kv.shape[1]
    actual_scale = head_dim**-0.5 if scale is None else scale

    if batch == 0 or seq_len == 0:
        return torch.zeros_like(q)

    q_f = q.float()
    local_f = local_kv.float()
    comp_f = compressed_kv.float()
    sink_f = sink.float()
    out = torch.empty((batch, seq_len, heads, head_dim), device=q.device, dtype=torch.float32)

    for row in range(seq_len):
        parts_k: list[torch.Tensor] = []
        parts_scores: list[torch.Tensor] = []
        if window > 0:
            lo = max(0, row - window + 1)
            loc = local_f[:, lo : row + 1]
            parts_k.append(loc)
            parts_scores.append(torch.einsum("bhd,bkd->bhk", q_f[:, row], loc) * actual_scale)

        visible = min((row + 1) // ratio, comp_len)
        if indices is None:
            if visible > 0:
                comp = comp_f[:, :visible]
                parts_k.append(comp)
                parts_scores.append(torch.einsum("bhd,bkd->bhk", q_f[:, row], comp) * actual_scale)
        else:
            row_ids = indices[:, row]
            ok = (row_ids >= 0) & (row_ids < visible)
            if comp_len > 0 and row_ids.shape[-1] > 0:
                safe = row_ids.long().clamp(0, comp_len - 1)
                b_idx = torch.arange(batch, device=q.device)[:, None]
                comp = comp_f[b_idx, safe]
                sc = torch.einsum("bhd,bkd->bhk", q_f[:, row], comp) * actual_scale
                sc = sc.masked_fill(~ok.unsqueeze(1), -torch.inf)
                parts_k.append(comp)
                parts_scores.append(sc)

        sink_col = sink_f.view(1, heads, 1).expand(batch, heads, 1)
        if parts_scores:
            all_scores = torch.cat([*parts_scores, sink_col], dim=-1)
            probs = torch.softmax(all_scores, dim=-1)[..., :-1]
            all_v = torch.cat(parts_k, dim=1)
            out[:, row] = torch.einsum("bhk,bkd->bhd", probs, all_v)
        else:
            out[:, row].zero_()

    return out.to(q.dtype)


def lightning_index_scores_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
    ratio: int = 1,
    scale: float | None = None,
) -> torch.Tensor:
    actual_rows = q.shape[1] - start if rows is None else rows
    actual_width = k.shape[1] if width is None else width
    actual_scale = q.shape[-1] ** -0.5 if scale is None else scale

    q_slice = q[:, start : start + actual_rows].float()
    k_slice = k[:, :actual_width].float()
    w_slice = weights[:, start : start + actual_rows].float()

    dots = torch.einsum("brhd,bkd->brhk", q_slice, k_slice) * actual_scale
    scores = (w_slice.unsqueeze(-1) * F.relu(dots)).sum(dim=2)

    q_pos = torch.arange(start, start + actual_rows, device=q.device)[:, None]
    k_pos = torch.arange(actual_width, device=q.device)[None, :]
    visible = k_pos < ((q_pos + 1) // ratio)
    return scores.masked_fill(~visible.unsqueeze(0), -torch.inf)


def block_relu_scores_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    actual_rows = q.shape[1] - start if rows is None else rows
    actual_width = k.shape[1] if width is None else width

    q_slice = q[:, start : start + actual_rows].float()
    k_slice = k[:, :actual_width].float()
    dots = torch.einsum("brhd,bkd->brhk", q_slice, k_slice)
    scores = F.relu(dots).sum(dim=2)

    lo_s = lo[start : start + actual_rows][:, None]
    hi_s = hi[start : start + actual_rows][:, None]
    cols = torch.arange(actual_width, device=q.device)[None, :]
    valid = (cols >= lo_s) & (cols < hi_s)
    return scores.masked_fill(~valid.unsqueeze(0), -torch.inf)


def block_max_scores_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    block_size: int,
    *,
    start: int = 0,
    rows: int | None = None,
    width: int | None = None,
) -> torch.Tensor:
    batch, seq_q, heads, _ = q.shape
    seq_k = k.shape[1]
    num_blocks = math.ceil(seq_k / block_size) if seq_k > 0 else 0
    actual_rows = seq_q - start if rows is None else rows
    actual_width = num_blocks if width is None else width

    if batch == 0 or actual_rows == 0 or actual_width == 0:
        return torch.empty((batch, actual_rows, heads, actual_width), device=q.device, dtype=torch.float32)

    key_limit = min(seq_k, actual_width * block_size)
    q_slice = q[:, start : start + actual_rows].float()
    k_slice = k[:, :key_limit].float()
    dots = torch.einsum("brhd,bkd->brhk", q_slice, k_slice)
    pad = actual_width * block_size - key_limit
    if pad > 0:
        dots = F.pad(dots, (0, pad), value=-torch.inf)
    scores = dots.unflatten(-1, (actual_width, block_size)).amax(dim=-1)

    q_pos = torch.arange(start, start + actual_rows, device=q.device)[:, None]
    blocks = torch.arange(actual_width, device=q.device)[None, :]
    valid = blocks < (q_pos // block_size)
    return scores.masked_fill(~valid[None, :, None, :], -torch.inf)
