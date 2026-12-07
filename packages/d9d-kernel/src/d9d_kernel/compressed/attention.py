from collections.abc import Callable
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint

from ..dsa.device import supports_sparse_triton


@triton.jit
def _rows(
    Q: tl.tensor,
    KV: tl.tensor,
    IDs: tl.tensor,
    Sink: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    Grad: tl.tensor,
    Dq: tl.tensor,
    Dkv: tl.tensor,
    Ds: tl.tensor,
    N: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    COUNT: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    BD: tl.constexpr,
    BACKWARD: tl.constexpr,
    Start: tl.tensor,
    First: tl.tensor,
    Delta: tl.tensor,
):
    lane = tl.program_id(0).to(tl.int64)
    row = lane + Start
    h = tl.program_id(1) * 16 + tl.arange(0, 16)
    batch = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BD)
    offset = ((batch * N + row) * H + h[:, None]) * D + d[None, :]
    active = (h[:, None] < H) & (d[None, :] < D)
    q = tl.load(Q + offset, active, 0)
    sink = tl.load(Sink + h, h < H, 0).to(tl.float32)
    acc = tl.full((16, BD), 0, tl.float32)
    stat = (batch * N + row) * H + h
    if BACKWARD:
        g = tl.load(Grad + offset, active, 0)
        o = tl.load(Out + offset, active, 0)
        delta = tl.sum(g.to(tl.float32) * o.to(tl.float32), 1)
        lse = tl.load(Lse + stat, h < H, 0)
        if Delta is not None:
            tl.store(Delta + lane * H + h, delta, h < H)
        tl.store(Ds + stat, -delta * tl.exp(sink - lse), h < H)
    else:
        mx = sink
        denom = tl.full((16,), 1, tl.float32)
    visible = (row + 1) // R
    stop = visible - First if IDs is None else COUNT
    for tile in range(tl.cdiv(W + stop, 32)):
        slot = tile * 32 + tl.arange(0, 32)
        j = slot - W
        if IDs is None:
            block = First + j
        else:
            block = tl.load(IDs + (batch * N + row) * COUNT + j, (j >= 0) & (j < COUNT), -1)
        token = row - W + 1 + slot
        ok = tl.where(slot < W, token >= 0, (j < stop) & (block >= 0) & (block < visible))
        key = tl.where(slot < W, token, N + block)
        addr = (batch * M + key[:, None]) * D + d[None, :]
        mask = ok[:, None] & (d[None, :] < D)
        v = tl.load(KV + addr, mask, 0)
        score = tl.where(ok[None, :], tl.dot(q, tl.trans(v)) * D**-0.5, -float("inf"))
        if BACKWARD:
            p = tl.exp(score - lse[:, None])
            p = tl.where(h[:, None] < H, p, 0)
            ds = p * (tl.dot(g, tl.trans(v)) - delta[:, None]) * (D**-0.5)
            acc += tl.dot(ds.to(v.dtype), v)
            dv = tl.dot(tl.trans(p.to(g.dtype)), g) + tl.dot(tl.trans(ds.to(q.dtype)), q)
            tl.atomic_add(Dkv + addr, dv, mask, sem="relaxed")
        else:
            new = tl.maximum(mx, tl.max(score, 1))
            stable = tl.where(new == -float("inf"), 0.0, new)
            old = tl.exp(mx - stable)
            p = tl.exp(score - stable[:, None])
            denom = denom * old + tl.sum(p, 1)
            acc = acc * old[:, None] + tl.dot(p.to(v.dtype), v)
            mx = new
    if BACKWARD:
        if Delta is not None:
            offset = (lane * H + h[:, None]) * D + d[None, :]
        tl.store(Dq + offset, acc, active)
    else:
        tl.store(Out + offset, acc / denom[:, None], active)
        tl.store(Lse + stat, mx + tl.log(denom), h < H)


@triton.jit
def _prefix_forward(
    Q: tl.tensor,
    KV: tl.tensor,
    Sink: tl.tensor,
    Out: tl.tensor,
    Lse: tl.tensor,
    N: tl.constexpr,
    M: tl.constexpr,
    W: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * 2
    batch = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, 32)
    row = start + lane // 16
    head = lane % 16
    d = tl.arange(0, BD)
    stat = (batch * N + row) * 16 + head
    off = stat[:, None] * BD + d[None, :]
    q = tl.load(Q + off, row[:, None] < N, 0)
    mx = tl.load(Sink + head).to(tl.float32) * 1.4426950408889634
    denom = tl.full((32,), 1.0, tl.float32)
    acc = tl.full((32, BD), 0.0, tl.float32)
    prefix = (start + 1) // R
    # The windows overlap except for one token per query. A summary can close at the second query.
    for extra in tl.static_range(2):
        if extra == 0:
            extra_key = tl.where(row == start, start - W + 1, row)
            extra_valid = (extra_key >= 0) & (row < N)
        else:
            extra_key = tl.full((32,), 0, tl.int64) + N + prefix
            extra_valid = (row < N) & ((row + 1) // R > prefix)
        extra_val = tl.load(KV + ((batch * M + extra_key[:, None]) * BD + d[None, :]), extra_valid[:, None], 0)
        extra_score = tl.where(
            extra_valid,
            tl.sum(q.to(tl.float32) * extra_val.to(tl.float32), 1) * (BD**-0.5 * 1.4426950408889634),
            -float("inf"),
        )
        new = tl.maximum(mx, extra_score)
        stable = tl.where(new == -float("inf"), 0.0, new)
        old = tl.exp2(mx - stable)
        extra_p = tl.exp2(extra_score - stable)
        denom = denom * old + extra_p
        acc = acc * old[:, None] + extra_p.to(extra_val.dtype).to(tl.float32)[:, None] * extra_val.to(tl.float32)
        mx = new
    stop = W - 1 + prefix
    for block in range(tl.cdiv(stop, BK)):
        slot = block * BK + tl.arange(0, BK)
        key = tl.where(slot < W - 1, start - W + 2 + slot, N + slot - (W - 1))
        valid = (slot < stop) & (key >= 0)
        val = tl.load(KV + (batch * M + key[:, None]) * BD + d[None, :], valid[:, None], 0)
        score = tl.where(valid[None, :], tl.dot(q, tl.trans(val)) * (BD**-0.5 * 1.4426950408889634), -float("inf"))
        new = tl.maximum(mx, tl.max(score, 1))
        stable = tl.where(new == -float("inf"), 0.0, new)
        old = tl.exp2(mx - stable)
        p = tl.exp2(score - stable[:, None])
        denom = denom * old + tl.sum(p, 1)
        acc = tl.dot(p.to(val.dtype), val, acc * old[:, None])
        mx = new
    tl.store(Out + off, acc / denom[:, None], row[:, None] < N)
    tl.store(Lse + stat, (mx + tl.log2(denom)) * 0.6931471805599453, row < N)


@triton.jit
def _prefix_backward_scores(
    Score: tl.tensor,
    Dp: tl.tensor,
    Lse: tl.tensor,
    Delta: tl.tensor,
    P: tl.tensor,
    Ds: tl.tensor,
    ROWS: tl.tensor,
    WIDTH: tl.tensor,
    SCALE: tl.constexpr,
):
    idx = tl.program_id(0).to(tl.int64) * 512 + tl.arange(0, 512)
    row = idx // WIDTH
    valid = row < ROWS
    score = tl.load(Score + idx, valid, 0)
    dp = tl.load(Dp + idx, valid, 0)
    lse = tl.load(Lse + row, valid, 0)
    delta = tl.load(Delta + row, valid, 0)
    p = tl.exp(score * SCALE - lse)
    tl.store(P + idx, p, valid)
    tl.store(Ds + idx, p * (dp - delta) * SCALE, valid)


def _prefix_backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    sink: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    w: int,
    r: int,
    grad: torch.Tensor,
    dq: torch.Tensor,
    dkv: torch.Tensor,
    dsink: torch.Tensor,
) -> None:
    batch, n, heads, dim = q.shape
    # Cap each fp32 score matrix at 512 MiB and align chunks to compressor windows.
    chunk = max(r, min(4096, (1 << 27) // (heads * (n // r) * r) * r))
    for b in range(batch):
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            tokens = end - start
            rows = tokens * heads
            prefix = start // r
            local_dq = torch.empty((rows, dim), device=q.device, dtype=torch.float32)
            delta = torch.empty(rows, device=q.device, dtype=torch.float32)
            # The dense prefix is visible to every query in this chunk. The row kernel
            # covers the sink, window and summaries completed inside the chunk.
            cast(Callable[..., None], _rows[tokens, triton.cdiv(heads, 16), 1])(
                q[b],
                kv[b],
                None,
                sink,
                o[b],
                lse[b],
                grad[b],
                local_dq,
                dkv[b],
                dsink[b],
                n,
                kv.size(1),
                heads,
                dim,
                0,
                w,
                r,
                dim,
                BACKWARD=True,
                Start=start,
                First=prefix,
                Delta=delta,
                num_stages=2,
            )
            chunk_dq = dq[b, start:end].view(rows, dim)
            if not prefix:
                chunk_dq.copy_(local_dq)
                continue
            q_rows = q[b, start:end].view(rows, dim)
            g_rows = grad[b, start:end].view(rows, dim)
            keys = kv[b, n : n + prefix]
            scores = torch.mm(q_rows, keys.T, out_dtype=torch.float32)
            dp = torch.mm(g_rows, keys.T, out_dtype=torch.float32)
            prob = q.new_empty((rows, prefix))
            ds = torch.empty_like(prob)
            cast(Callable[..., None], _prefix_backward_scores[triton.cdiv(rows * prefix, 512),])(
                scores,
                dp,
                lse[b, start:end],
                delta,
                prob,
                ds,
                rows,
                prefix,
                dim**-0.5,
            )
            del scores, dp
            torch.add(local_dq, torch.mm(ds, keys, out_dtype=torch.float32), out=chunk_dq)
            prefix_grad = dkv[b, n : n + prefix]
            prefix_grad.add_(torch.mm(prob.T, g_rows, out_dtype=torch.float32))
            prefix_grad.add_(torch.mm(ds.T, q_rows, out_dtype=torch.float32))


_MIN_HCA_PREFIX_SEQUENCE = 1 << 16


def _launch(
    q: torch.Tensor,
    kv: torch.Tensor,
    ids: torch.Tensor | None,
    sink: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    w: int,
    r: int,
    grad: torch.Tensor | None = None,
    dq: torch.Tensor | None = None,
    dkv: torch.Tensor | None = None,
    ds: torch.Tensor | None = None,
) -> None:
    b, n, h, d = q.shape
    with torch.cuda.device(q.device):
        if (
            ids is None
            and r == 128
            and w == 128
            and h == 16
            and d == 512
            and _MIN_HCA_PREFIX_SEQUENCE <= n <= 1 << 20
            and torch.cuda.get_device_capability(q.device) == (9, 0)
        ):
            if grad is None:
                cast(Callable[..., None], _prefix_forward[triton.cdiv(n, 2), b])(
                    q,
                    kv,
                    sink,
                    o,
                    lse,
                    n,
                    kv.size(1),
                    w,
                    r,
                    64,
                    d,
                    num_warps=4,
                    num_stages=2,
                )
                return
            if dq is not None and dkv is not None and ds is not None:
                _prefix_backward(q, kv, sink, o, lse, w, r, grad, dq, dkv, ds)
                return
        cast(Callable[..., None], _rows[n, triton.cdiv(h, 16), b])(
            q,
            kv,
            ids,
            sink,
            o,
            lse,
            grad,
            dq,
            dkv,
            ds,
            n,
            kv.size(1),
            h,
            d,
            0 if ids is None else ids.size(-1),
            w,
            r,
            max(16, triton.next_power_of_2(d)),
            grad is not None,
            0,
            0,
            None,
            num_stages=1 if grad is not None and ids is None else 3,
        )


class _CompressedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, kv: torch.Tensor, ids: torch.Tensor | None, sink: torch.Tensor, w: int, r: int
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:-1], dtype=torch.float32)
        _launch(q, kv, ids, sink, out, lse, w, r)
        ctx.save_for_backward(q, kv, ids, sink, out, lse)
        ctx.window = w
        ctx.ratio = r
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor, None, None]:
        q, kv, ids, sink, o, lse = ctx.saved_tensors
        dq = torch.empty_like(q)
        dkv = torch.zeros_like(kv, dtype=torch.float32)
        ds = torch.empty_like(lse)
        _launch(q, kv, ids, sink, o, lse, ctx.window, ctx.ratio, grad_outputs[0].contiguous(), dq, dkv, ds)
        return dq, dkv.to(kv.dtype), None, ds.sum((0, 1)).to(sink.dtype), None, None


def compressed_attention(
    q: torch.Tensor,
    local: torch.Tensor,
    compressed: torch.Tensor,
    ids: torch.Tensor | None,
    sink: torch.Tensor,
    window: int,
    ratio: int,
) -> torch.Tensor:
    """Attends to local tokens and visible compressed rows with a learned per-head softmax sink.

    All query heads share one key-value row per token and per compressed row. The keys also serve as the values.

    Args:
        q: Queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        local: Shared key-value rows of the tokens. Shape: ``(batch, seq_len, head_dim)``.
        compressed: Shared key-value rows of the compressed blocks. Shape: ``(batch, seq_len // ratio, head_dim)``.
        ids: Compressed blocks that each query attends to, or ``None`` for all of them. A query skips negative IDs
            and blocks that are not complete at its position. Shape: ``(batch, seq_len, count)``.
        sink: Logit of the softmax sink of each head. Shape: ``(heads,)``.
        window: Number of most recent tokens that each query attends to, including itself.
        ratio: Number of tokens in one compressed block.

    Returns:
        One shared-KV attention output per query head. Shape: ``(batch, seq_len, heads, head_dim)``.

    Raises:
        ValueError: If the input shapes, devices, window or compression ratio are incompatible.
    """
    b, n, h, d = q.shape
    if (
        min(window, ratio, h, d) < 1
        or local.shape != (b, n, d)
        or compressed.shape != (b, n // ratio, d)
        or sink.shape != (h,)
        or any(t.device != q.device for t in (local, compressed, sink))
        or (
            ids is not None
            and (
                ids.ndim != 3
                or ids.shape[:2] != (b, n)
                or ids.device != q.device
                or ids.dtype not in {torch.int32, torch.int64}
            )
        )
    ):
        raise ValueError(
            "Expected q of shape (batch, seq_len, heads, head_dim), local of shape (batch, seq_len, head_dim), "
            "compressed of shape (batch, seq_len // ratio, head_dim), sink of shape (heads,), integer ids of shape "
            "(batch, seq_len, count), positive window and ratio, and all tensors on one device, got "
            f"q ({tuple(q.shape)}), local ({tuple(local.shape)}), compressed ({tuple(compressed.shape)}), "
            f"sink ({tuple(sink.shape)}), ids ({None if ids is None else (tuple(ids.shape), ids.dtype)}), "
            f"window ({window}) and ratio ({ratio})."
        )
    kv = torch.cat((local, compressed), 1).contiguous()
    if (
        b
        and n
        and supports_sparse_triton(q)
        and q.dtype == kv.dtype == torch.bfloat16
        and d <= 512
        and not torch.are_deterministic_algorithms_enabled()
    ):
        return _CompressedAttention.apply(
            q.contiguous(), kv, None if ids is None else ids.contiguous(), sink.contiguous(), min(n, window), ratio
        )
    if not n:
        return q + kv.sum() * 0 + sink.sum() * 0
    if torch.is_grad_enabled() and kv.requires_grad:
        kv = kv.float()  # Shared summaries receive gradient contributions from many queries.
    pos = torch.arange(n, device=q.device)
    width = min(window, n)
    step = max(1, (1 << 21) // max(1, b * (width + (compressed.size(1) if ids is None else ids.size(-1))) * max(h, d)))
    output = []

    def chunk(start: int) -> torch.Tensor:
        rows = pos[start : start + step]
        local_ids = (rows[:, None] - width + 1 + pos[:width]).expand(b, -1, -1)
        blocks = pos[: compressed.size(1)].expand(b, len(rows), -1) if ids is None else ids[:, start : start + step]
        valid = (blocks >= 0) & (blocks < (rows[:, None] + 1) // ratio)
        idx = torch.cat((local_ids, (n + blocks).masked_fill(~valid, -1)), -1)
        values = kv[torch.arange(b, device=q.device)[:, None, None], idx.clamp_min(0).long()].float()
        values.masked_fill_(idx[..., None] < 0, 0.0)
        with torch.autocast(q.device.type, enabled=False):
            scores = torch.einsum("brhd,brkd->brhk", q[:, start : start + step].float(), values) * d**-0.5
            logits = torch.cat(
                (
                    scores.masked_fill(idx[:, :, None] < 0, -torch.inf),
                    sink.float().expand(b, len(rows), h).unsqueeze(-1),
                ),
                -1,
            )
            return torch.einsum("brhk,brkd->brhd", logits.softmax(-1)[..., :-1], values).to(q.dtype)

    for start in range(0, n, step):
        output.append(
            checkpoint(chunk, start, use_reentrant=False, preserve_rng_state=False)
            if torch.is_grad_enabled() and step < n
            else chunk(start)
        )
    return torch.cat(output, 1)
