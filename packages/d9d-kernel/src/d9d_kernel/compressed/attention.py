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
):
    row = tl.program_id(0).to(tl.int64)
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
        tl.store(Ds + stat, -delta * tl.exp(sink - lse), h < H)
    else:
        mx = sink
        denom = tl.full((16,), 1, tl.float32)
    visible = (row + 1) // R
    stop = visible if IDs is None else COUNT
    for tile in range(tl.cdiv(W + stop, 32)):
        slot = tile * 32 + tl.arange(0, 32)
        j = slot - W
        if IDs is None:
            block = j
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
        tl.store(Dq + offset, acc, active)
    else:
        tl.store(Out + offset, acc / denom[:, None], active)
        tl.store(Lse + stat, mx + tl.log(denom), h < H)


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

    Returns:
        One shared-KV attention output per query head.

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
        raise ValueError("Incompatible compressed attention inputs.")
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
