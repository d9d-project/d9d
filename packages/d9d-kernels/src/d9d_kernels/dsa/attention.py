from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton.runtime import JITFunction
from triton.tools.tensor_descriptor import TensorDescriptor

from .backward import _backward_group, _backward_row
from .forward import _forward_group, _forward_row


@dataclass(frozen=True)
class IndexedKeys:
    """Selected token indices and optional broadcast attention bias."""

    indices: torch.Tensor
    bias: torch.Tensor | None

    def within_segments(self, segments: torch.Tensor) -> "IndexedKeys":
        """Restricts selected indices to the query's packed sequence.

        Returns:
            Indices with cross-segment slots marked as padding.
        """
        other_segment = segments[self.indices.long().clamp(0, segments.numel() - 1)] != segments[:, None]
        return IndexedKeys(self.indices.masked_fill(other_segment, -1), self.bias)

    def dense_mask(self, dtype: torch.dtype) -> torch.Tensor:
        """Builds the additive mask for a dense SDPA backend.

        Returns:
            The input bias restricted to selected keys.
        """
        batch, seq, _ = self.indices.shape
        # The spare column receives -1 slots. Aligned row strides allow fused SDPA.
        row_stride = triton.cdiv(seq + 1, 8) * 8
        mask = torch.full((batch, seq, row_stride), -torch.inf, dtype=dtype, device=self.indices.device)
        mask.scatter_(-1, self.indices.long().masked_fill(self.indices < 0, seq), 0.0)
        mask = mask[:, None, :, :seq]
        return mask if self.bias is None else mask + self.bias

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, *, is_causal: bool = False
    ) -> torch.Tensor:
        """Applies the selected attention pattern to projected queries, keys and values.

        Returns:
            The weighted values of the selected keys.
        """
        batch, seq, heads, dim = q.shape
        selection = self
        if is_causal:
            queries = torch.arange(seq, device=q.device)[:, None]
            selection = IndexedKeys(self.indices.masked_fill(self.indices > queries, -1), self.bias)
        # On H100, fused dense backward wins at high selection density. Bound the mask workspace.
        dense_training = (
            torch.is_grad_enabled()
            and self.bias is None
            and self.indices.size(-1) * 4 >= seq
            and batch * seq**2 <= 2**26
            and seq % 8 == 0
            and v.size(-1) <= dim
            and dim in {128, 192}
            and torch.cuda.get_device_capability(q.device) == (9, 0)
        )
        if dense_training:
            mask = selection.dense_mask(q.dtype)
            query, key = q.transpose(1, 2), k.transpose(1, 2)
            value = F.pad(v, (0, dim - v.size(-1))).transpose(1, 2) if v.size(-1) != dim else v.transpose(1, 2)
            gqa = heads != k.size(2)
            params = torch.backends.cuda.SDPAParams(
                query,
                key,
                value,
                mask,
                0.0,
                False,  # ruff: ignore[boolean-positional-value-in-call] - SDPAParams takes positional arguments.
                gqa,
            )
            backend = None
            if dim == 128 and torch.backends.cuda.can_use_cudnn_attention(params):
                backend = SDPBackend.CUDNN_ATTENTION
            elif torch.backends.cuda.can_use_efficient_attention(params):
                backend = SDPBackend.EFFICIENT_ATTENTION
            if backend is not None:
                with sdpa_kernel(backend):
                    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scale, enable_gqa=gqa)
                return out[..., : v.size(-1)].transpose(1, 2)
        return indexed_attention(q, k, v, selection.indices, selection.bias, scale)


def _can_gather_rows(tensor: torch.Tensor) -> bool:
    batch, seq, heads, width = tensor.shape
    bs, ss, hs, ds = tensor.stride()
    # Blackwell gather4 takes signed 32-bit row coordinates and 16-byte aligned rows.
    return (
        0 < batch * seq * heads < 2**31
        and ds == 1
        and hs % 8 == 0
        and ss == heads * hs
        and (batch == 1 or bs == seq * ss)
        and width % 8 == 0
        and tensor.data_ptr() % 16 == 0
    )


def _descriptor(tensor: torch.Tensor, width: int) -> TensorDescriptor:
    return TensorDescriptor.from_tensor(tensor.flatten(0, 2), [1, width])


def _config(tile: int, warps: int, interleave: int | None = None) -> triton.Config:
    options = {"TILE": tile}
    if interleave is not None:
        options["INTERLEAVE"] = interleave
    return triton.Config(options, num_warps=warps)


_LAUNCH_CONFIGS = {
    _forward_row: [_config(32, 4), _config(32, 2)],
    _forward_group: [_config(64, 4), _config(32, 2)],
    _backward_row: [_config(32, 4, 1), _config(32, 4, 16), _config(16, 2, 16)],
    _backward_group: [_config(32, 4, 1), _config(32, 4, 16), _config(64, 8, 1)],
}
_measured: dict[tuple[Any, ...], triton.Config] = {}


def _launch(
    kernel: JITFunction,
    grid: tuple[int, int, int],
    q: torch.Tensor,
    k: torch.Tensor | TensorDescriptor,
    v: torch.Tensor | TensorDescriptor,
    *args: Any,
    **meta: Any,
) -> None:
    # Sizes and strides are scalar kernel arguments. Keep only metadata in the cache.
    key = (
        kernel,
        grid,
        q.device,
        q.dtype,
        *(a.dtype if isinstance(a, torch.Tensor) else a for a in args),
        *meta.items(),
    )
    config = _measured.get(key)
    if config is None:
        candidates = _LAUNCH_CONFIGS[kernel]
        if torch.cuda.is_current_stream_capturing():
            config = candidates[0]
        else:
            # Autotuner mutates its current arguments during benchmarking. Each cold caller owns its instance.
            tuner = triton.autotune(
                configs=candidates,
                key=["S", "H", "GROUP", "COUNT", "D", "DV", "QS", "KS", "VS", "BS", "GS", "TMA"],
                reset_to_zero=["Dk", "Dv"] if kernel in {_backward_row, _backward_group} else None,
                cache_results=True,
            )(kernel)
            cast(Callable[..., None], tuner[grid])(q, k, v, *args, **meta)
            _measured[key] = tuner.best_config
            return
    cast(Callable[..., None], kernel[grid])(q, k, v, *args, **meta, **config.all_kwargs())


_KEY_SPLITS = 16
_MIN_SPLIT_SEQUENCE = 1 << 16
_SPLIT_DQ_ELEMENTS = 1 << 26


def _split_key_backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dq: torch.Tensor, *args: Any) -> None:
    batch, seq, heads, dim = q.shape
    # Limit the FP32 partial query gradients to 256 MiB and reuse them across query chunks.
    chunk = min(seq, max(1, _SPLIT_DQ_ELEMENTS // (batch * heads * dim)))
    partial = q.new_empty((batch, chunk, heads, dim), dtype=torch.float32)
    for start in range(0, seq, chunk):
        rows = min(seq - start, chunk)
        active = partial[:, :rows]
        active.zero_()
        grid = (rows, k.size(2), batch * _KEY_SPLITS)
        cast(Callable[..., None], _backward_group[grid])(
            q,
            k,
            v,
            *args,
            partial,
            TILE=32,
            HEADS=16,
            TMA=False,
            INTERLEAVE=1,
            SPLITS=_KEY_SPLITS,
            QUERY_START=start,
            QUERY_CHUNK=chunk,
            num_warps=2,
        )
        dq[:, start : start + rows].copy_(active)


class _IndexedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        bias: torch.Tensor | None,
        scale: float,
    ) -> torch.Tensor:
        batch, seq, heads, dim = q.shape
        kv_heads, value_dim = v.shape[-2:]
        group = heads // kv_heads
        bd = max(16, triton.next_power_of_2(dim))
        bv = max(16, triton.next_power_of_2(value_dim))
        out = q.new_empty((batch, seq, heads, value_dim))
        lse = q.new_empty((batch, seq, heads), dtype=torch.float32)
        capability = torch.cuda.get_device_capability(q.device)
        grouped_width = max(bd, bv) <= 256
        tma = grouped_width and capability in {(10, 0), (10, 3)} and _can_gather_rows(k) and _can_gather_rows(v)
        sizes = (seq, heads, group, indices.size(-1), dim, value_dim)
        strides = (q.stride(), k.stride(), v.stride())
        bias_strides = bias.stride() if bias is not None else ()
        args = (indices, bias, out, lse, *sizes, *strides, bias_strides, scale, bd, bv)
        ctx.grouped = grouped_width and group >= 4 and (capability == (9, 0) or tma)
        ctx.tma = tma
        if tma or ctx.grouped:
            tile_heads = max(16, min(64, triton.next_power_of_2(group)))
            grid = (seq, kv_heads * triton.cdiv(group, tile_heads), batch)
            _launch(
                _forward_group,
                grid,
                q,
                _descriptor(k, bd) if tma else k,
                _descriptor(v, bv) if tma else v,
                *args,
                HEADS=tile_heads,
                TMA=tma,
            )
        else:
            _launch(_forward_row, (seq, heads, batch), q, k, v, *args)
        ctx.save_for_backward(q, k, v, indices, bias, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None]:
        (grad,) = grad_outputs
        q, k, v, indices, bias, out, lse = ctx.saved_tensors
        batch, seq, heads, dim = q.shape
        value_dim = v.size(-1)
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
        group = heads // k.size(2)
        bd = max(16, triton.next_power_of_2(dim))
        bv = max(16, triton.next_power_of_2(value_dim))
        args = (
            indices,
            bias,
            out,
            lse,
            grad,
            dk,
            dv,
            seq,
            heads,
            group,
            indices.size(-1),
            dim,
            value_dim,
            q.stride(),
            k.stride(),
            v.stride(),
            grad.stride(),
            bias.stride() if bias is not None else (),
            ctx.scale,
            bd,
            bv,
        )
        with torch.cuda.device(q.device):
            # FP16 score gradients can overflow before multiplication by the keys.
            grouped = ctx.grouped and q.dtype == torch.bfloat16
            # On Hopper, splitting wide selections improves locality of the K/V gradient updates.
            if (
                grouped
                and not ctx.tma
                and seq >= _MIN_SPLIT_SEQUENCE
                and indices.size(-1) == 2048
                and group == 4
                and dim == value_dim == 128
                and batch <= 65535 // _KEY_SPLITS
            ):
                _split_key_backward(q, k, v, dq, *args)
            elif grouped:
                tile_heads = max(16, min(64, triton.next_power_of_2(group)))
                grid = (seq, k.size(2) * triton.cdiv(group, tile_heads), batch)
                _launch(
                    _backward_group,
                    grid,
                    q,
                    _descriptor(k, bd) if ctx.tma else k,
                    _descriptor(v, bv) if ctx.tma else v,
                    *args,
                    dq,
                    HEADS=tile_heads,
                    TMA=ctx.tma,
                    QUERY_START=0,
                    QUERY_CHUNK=seq,
                    SPLITS=1,
                )
            else:
                _launch(_backward_row, (seq, heads, batch), q, k, v, *args, dq)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, None


def indexed_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, bias: torch.Tensor | None, scale: float
) -> torch.Tensor:
    """Computes attention over the selected key rows of each query.

    Args:
        q: Projected queries. Shape: ``(batch, seq, heads, dim)``.
        k: Projected keys. Shape: ``(batch, seq, kv_heads, dim)``.
        v: Projected values. Shape: ``(batch, seq, kv_heads, value_dim)``.
        indices: Unique key indices per query, padded with -1. Shape: ``(batch, seq, count)``.
        bias: Optional additive bias broadcast to ``(batch, heads, seq, seq)``.
        scale: Multiplier for the query-key dot product.

    Returns:
        Attention outputs. Shape: ``(batch, seq, heads, value_dim)``.

    Raises:
        ValueError: If the input shapes, devices, dtypes or bias are incompatible.
        RuntimeError: If deterministic algorithms are required for gradient accumulation.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or indices.ndim != 3:
        raise ValueError("Expected rank-four queries, keys and values and rank-three indices.")
    batch, seq, heads, dim = q.shape
    if (
        k.shape[:2] != (batch, seq)
        or k.shape[:3] != v.shape[:3]
        or k.size(-1) != dim
        or indices.shape[:2] != (batch, seq)
        or min(k.size(2), heads, dim, v.size(-1)) < 1
        or heads % k.size(2)
    ):
        raise ValueError(
            f"Incompatible indexed attention shapes: Q {q.shape}, K {k.shape}, V {v.shape}, indices {indices.shape}."
        )
    if (
        q.dtype not in {torch.float16, torch.bfloat16}
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or indices.dtype not in {torch.int32, torch.int64}
        or not q.is_cuda
        or any(t.device != q.device for t in (k, v, indices))
    ):
        raise ValueError("Expected FP16 or BF16 Q/K/V and integer indices on the same CUDA device.")
    if bias is not None:
        if bias.device != q.device or not bias.is_floating_point() or bias.requires_grad:
            raise ValueError("Expected a constant floating-point attention bias on the query device.")
        bias = bias.expand(batch, heads, seq, seq)
    if torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled():
        raise RuntimeError("Indexed attention gradient accumulation requires atomic additions.")

    with torch.cuda.device(q.device):
        return _IndexedAttention.apply(q, k, v, indices.contiguous(), bias, scale)
