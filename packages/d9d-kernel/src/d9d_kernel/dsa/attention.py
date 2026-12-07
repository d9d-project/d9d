from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Protocol, cast

import torch
import torch.nn.functional as F
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from triton.runtime import JITFunction
from triton.tools.tensor_descriptor import TensorDescriptor

from .backward import _backward_group, _backward_row, latent_gradients
from .device import supports_sparse_triton
from .forward import _forward_group, _forward_row
from .owner import key_tile_gradients

_SCORE_WORKSPACE_ELEMENTS = 1 << 27


def _projection_version(tensor: torch.Tensor) -> int:
    # A forward hook can modify a returned projection in place without changing its storage.
    return tensor._version  # ruff: ignore[private-member-access] - PyTorch's tensor version counter.


class TeacherScoreRecorder(Protocol):
    """Protocol for an auxiliary loss that consumes the teacher logits of an attention call chunk by chunk."""

    def consume(self, teacher: torch.Tensor, start: int) -> None:
        """Consumes the raw teacher logits of consecutive query rows that begin at ``start``."""
        ...

    def finish(self) -> torch.Tensor:
        """Returns the loss over all consumed rows."""
        ...


class TeacherScores:
    """The link from one indexed attention call to its auxiliary loss, released before backward."""

    def __init__(self, recorder: TeacherScoreRecorder, student_width: int) -> None:
        """Constructs the ``TeacherScores`` object.

        Args:
            recorder: The loss that consumes the teacher logits.
            student_width: The number of student scores per query, which bounds the workspace of a logit chunk.
        """
        self.student_width = student_width
        self._recorder: TeacherScoreRecorder | None = recorder
        self._teacher: tuple[torch.Tensor, torch.Tensor, int, int] | None = None

    def begin(self, query: torch.Tensor, key: torch.Tensor) -> bool:
        """Returns whether to collect scores for this pair of teacher projections.

        Args:
            query: Teacher queries of the attention call.
            key: Teacher keys of the attention call.

        Returns:
            Whether the attention call must pass its teacher logits to ``consume()``.
        """
        if self._teacher is not None or query.is_inference() or key.is_inference():
            # A wrapper can call attention twice and return either teacher. Recompute KL from the returned pair.
            self._recorder = self._teacher = None
        elif self._recorder is not None:
            self._teacher = query, key, _projection_version(query), _projection_version(key)
        return self._teacher is not None

    def consume(self, scores: torch.Tensor, start: int) -> None:
        """Passes ephemeral raw logits to the current loss.

        Args:
            scores: Raw teacher logits of consecutive query rows.
            start: Position of the first query row.
        """
        if self._recorder is not None:
            self._recorder.consume(scores, start)

    def loss(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor | None:
        """Returns the shared KL only when the attention module returned the same teacher projections.

        Args:
            query: Teacher queries that the attention module returned.
            key: Teacher keys that the attention module returned.

        Returns:
            The loss of the recorder, or ``None`` if the projections differ from the ones passed to ``begin()``.
        """
        recorder, teacher = self._recorder, self._teacher
        # A checkpoint can keep the mask alive through main backward, or replay the inner attention later.
        self._recorder = self._teacher = None
        if recorder is None or teacher is None:
            return None
        q, k, q_version, k_version = teacher
        if (
            q.dtype != query.dtype
            or k.dtype != key.dtype
            or not q.is_set_to(query)
            or not k.is_set_to(key)
            or _projection_version(q) != q_version
            or _projection_version(k) != k_version
        ):
            return None
        return recorder.finish()


def _value_prefix(k: torch.Tensor, width: int) -> torch.Tensor:
    if not 0 < width <= k.size(-1):
        raise ValueError(f"Expected the latent value width ({width}) between 1 and the key width ({k.size(-1)}).")
    return k[..., :width]


@dataclass(frozen=True)
class IndexedKeys:
    """Selected token indices and optional broadcast attention bias.

    Attributes:
        indices: Key indices of each query, padded with ``-1``. Shape: ``(batch, seq_len, count)``.
        bias: Additive attention bias that broadcasts to ``(batch, heads, seq_len, seq_len)``, or ``None``.
        block_size: Width of contiguous groups selected by the router, used to choose the backward kernel.
        consume_scores: Consumer of ephemeral teacher logit chunks, or ``None``.
    """

    indices: torch.Tensor
    bias: torch.Tensor | None
    block_size: int = 1
    consume_scores: TeacherScores | None = None

    def within_segments(self, segments: torch.Tensor) -> "IndexedKeys":
        """Restricts selected indices to the query's packed sequence.

        Args:
            segments: Packed sequence ID of each token. Shape: ``(seq_len,)``.

        Returns:
            Indices with cross-segment slots marked as padding.
        """
        other_segment = segments[self.indices.long().clamp(0, segments.numel() - 1)] != segments[:, None]
        return replace(self, indices=self.indices.masked_fill(other_segment, -1))

    def dense_mask(self, dtype: torch.dtype) -> torch.Tensor:
        """Builds the additive mask for a dense SDPA backend.

        Args:
            dtype: Data type of the mask.

        Returns:
            The input bias restricted to selected keys. Shape: ``(batch, 1, seq_len, seq_len)`` without a bias.
        """
        batch, seq, _ = self.indices.shape
        # The spare column receives -1 slots. Aligned row strides allow fused SDPA.
        row_stride = triton.cdiv(seq + 1, 8) * 8
        mask = torch.full((batch, seq, row_stride), -torch.inf, dtype=dtype, device=self.indices.device)
        mask.scatter_(-1, self.indices.long().masked_fill(self.indices < 0, seq), 0.0)
        mask = mask[:, None, :, :seq]
        return mask if self.bias is None else mask + self.bias

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor | int, scale: float, *, is_causal: bool = False
    ) -> torch.Tensor:
        """Applies the selected attention pattern to projected queries, keys and values.

        Pass a value width when the values are the leading channels of each key.

        Args:
            q: Projected queries. Shape: ``(batch, seq_len, heads, head_dim)``.
            k: Projected keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
            v: Projected values of shape ``(batch, seq_len, kv_heads, value_dim)``, or the number of leading key
                channels shared with the values.
            scale: Multiplier for the query-key dot product.
            is_causal: Whether to drop the selected keys that follow the query.

        Returns:
            The weighted values of the selected keys. Shape: ``(batch, seq_len, heads, value_dim)``.
        """
        batch, seq, heads, dim = q.shape
        value_width = v if isinstance(v, int) else None
        if isinstance(v, int):
            v = _value_prefix(k, v)
        selection = self
        if is_causal:
            queries = torch.arange(seq, device=q.device, dtype=self.indices.dtype)[:, None]
            selection = IndexedKeys(self.indices.masked_fill(self.indices > queries, -1), self.bias, self.block_size)
        if (
            not supports_sparse_triton(q)
            or torch.are_deterministic_algorithms_enabled()
            or (self.bias is not None and self.bias.requires_grad)
        ):
            return selection._torch_attention(q, k, v, scale)
        capability = torch.cuda.get_device_capability(q.device)
        if capability in {(10, 0), (10, 3)} and k.size(2) == 1 and max(dim, v.size(-1)) <= 256:
            # Slicing one KV group leaves token rows strided; TMA gather requires packed rows.
            k, v = k.contiguous(), v.contiguous()
        # On H100, fused dense backward wins at high selection density. Bound the mask workspace.
        dense_training = (
            torch.is_grad_enabled()
            and self.bias is None
            and self.indices.size(-1) * 4 >= seq
            and batch * seq**2 <= 2**26
            and seq % 8 == 0
            and v.size(-1) <= dim
            and dim in {128, 192}
            and capability == (9, 0)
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
        return indexed_attention(
            q,
            k,
            value_width if value_width is not None else v,
            selection.indices,
            selection.bias,
            scale,
            block_size=self.block_size,
            consume_scores=self.consume_scores,
        )

    def _torch_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        batch, seq, heads, dim = q.shape
        count = self.indices.size(-1)
        # Bound both gathered KV and the expanded heads used by the math GQA backend.
        chunk = max(1, (1 << 22) // max(1, batch * count * heads * (dim + v.size(-1))))
        batches = torch.arange(batch, device=q.device)[:, None, None]
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        # Cast before gathers so contributions to shared rows accumulate in fp32 across chunks.
        k, v = k.to(dtype), v.to(dtype)
        bias = self.bias
        if bias is not None:
            bias.expand(batch, heads, seq, seq)  # Validate broadcasting without materializing the full bias.
            bias = bias.reshape((1,) * (4 - bias.ndim) + bias.shape).to(dtype)
            batch_ids = batches.unsqueeze(-1) if bias.size(0) > 1 else 0
            head_ids = torch.arange(heads, device=q.device)[None, None, :, None] if bias.size(1) > 1 else 0

        def attend_rows(query: torch.Tensor, start: int) -> torch.Tensor:
            rows = query.size(1)
            ids = self.indices[:, start : start + rows]
            valid = (ids >= 0) & (ids < seq)
            keys = ids.clamp(0, seq - 1).long()
            mask = valid.unsqueeze(2)
            if bias is not None:
                # Index the original bias so its gradient keeps the original broadcast shape.
                row_ids = (
                    torch.arange(start, start + rows, device=q.device)[None, :, None, None] if bias.size(2) > 1 else 0
                )
                mask = bias[batch_ids, head_ids, row_ids, keys.unsqueeze(2) if bias.size(3) > 1 else 0].masked_fill(
                    ~mask, -torch.inf
                )
            with torch.autocast(q.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(
                    query.flatten(0, 1).unsqueeze(2).to(dtype),
                    k[batches, keys].masked_fill_(~valid[..., None, None], 0.0).flatten(0, 1).transpose(1, 2),
                    v[batches, keys].masked_fill_(~valid[..., None, None], 0.0).flatten(0, 1).transpose(1, 2),
                    attn_mask=mask.flatten(0, 1).unsqueeze(2),
                    scale=scale,
                    enable_gqa=heads != k.size(2),
                )
            return out.squeeze(2).unflatten(0, (batch, rows)).to(q.dtype)

        if seq <= chunk:
            return attend_rows(q, 0)
        return torch.cat(
            [
                checkpoint(
                    attend_rows, q[:, start : start + chunk], start, use_reentrant=False, preserve_rng_state=False
                )
                for start in range(0, seq, chunk)
            ],
            1,
        )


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
    v: torch.Tensor | TensorDescriptor | None,
    *args: Any,
    **meta: Any,
) -> None:
    # Sizes, strides and the scale are constexpr arguments: each new shape compiles the kernels and tunes the launch
    # once. The key holds the same values, so a tuned configuration never serves another shape.
    key = (
        kernel,
        grid,
        q.device,
        q.dtype,
        v is None,
        *(a.dtype if isinstance(a, torch.Tensor) else a for a in args),
        *meta.items(),
    )
    config = _measured.get(key)
    if config is None:
        candidates = _LAUNCH_CONFIGS[kernel]
        if q.size(-1) == 576 and meta.get("HEADS") == 16:
            config = _config(16, 8, 1) if kernel is _backward_group else _config(64 if v is None else 32, 8)
        elif torch.cuda.is_current_stream_capturing():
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


_KEY_TILE_PREFIX = 32768
_KEY_SPLITS = 16
_MIN_SPLIT_SEQUENCE = 1 << 16
_SPLIT_DQ_ELEMENTS = 1 << 26


def _split_key_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dq: torch.Tensor,
    indices: torch.Tensor,
    *args: Any,
    first_query: int,
) -> None:
    batch, seq, heads, dim = q.shape
    # Limit the fp32 partial query gradients to 256 MiB and reuse them across query chunks.
    chunk = min(seq, max(1, _SPLIT_DQ_ELEMENTS // (batch * heads * dim)))
    partial = q.new_empty((batch, chunk, heads, dim), dtype=torch.float32)
    for start in range(first_query, seq, chunk):
        rows = min(seq - start, chunk)
        active = partial[:, :rows]
        active.zero_()
        grid = (rows, k.size(2), batch * _KEY_SPLITS)
        cast(Callable[..., None], _backward_group[grid])(
            q,
            k,
            v,
            indices,
            *args,
            partial,
            TILE=16 if indices.size(-1) % 32 else 32,
            HEADS=16,
            TMA=False,
            INTERLEAVE=1,
            SPLITS=_KEY_SPLITS,
            QUERY_START=start,
            QUERY_CHUNK=chunk,
            HEAD_MAJOR_GRAD=True,
            num_warps=2,
        )
        dq[:, start : start + rows].copy_(active)


def _indexed_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    consume_scores: TeacherScores | None = None,
    shared_values: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, bool, bool]:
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
    latent = capability == (9, 0) and q.dtype == torch.bfloat16 and (group, dim, value_dim) == (16, 576, 512)
    grouped = latent or (grouped_width and group >= 4 and (capability == (9, 0) or tma))
    if (
        consume_scores is not None
        and grouped
        and capability == (9, 0)
        and bias is None
        and q.dtype == torch.bfloat16
        and batch == 1
        and group == 4
        and dim == value_dim == 128
        and indices.size(-1) in {2048, 2051}
        and consume_scores.begin(q, k)
    ):
        # Reuse teacher dots before advancing to the next query chunk; cap the fp32 workspace at 512 MiB.
        width = max(heads * indices.size(-1), consume_scores.student_width)
        chunk = min(seq, max(1, _SCORE_WORKSPACE_ELEMENTS // width))
        scores = q.new_empty((batch, chunk, heads, indices.size(-1)), dtype=torch.float32)
        for start in range(0, seq, chunk):
            rows = min(chunk, seq - start)
            cast(Callable[..., None], _forward_group[rows, kv_heads, batch])(
                q,
                k,
                v,
                *args,
                HEADS=group,
                TMA=False,
                Scores=scores,
                query_start=start,
                TILE=32,
                num_warps=2,
            )
            consume_scores.consume(scores[:, :rows], start)
    elif tma or grouped:
        tile_heads = max(16, min(64, triton.next_power_of_2(group)))
        grid = (seq, kv_heads * triton.cdiv(group, tile_heads), batch)
        _launch(
            _forward_group,
            grid,
            q,
            _descriptor(k, bd) if tma else k,
            None if shared_values else (_descriptor(v, bv) if tma else v),
            *args,
            HEADS=tile_heads,
            TMA=tma,
        )
    else:
        _launch(_forward_row, (seq, heads, batch), q, k, v, *args)
    return out, lse, grouped, tma


class _IndexedAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | int,
        indices: torch.Tensor,
        bias: torch.Tensor | None,
        scale: float,
        block_size: int,
        consume_scores: TeacherScores | None,
    ) -> torch.Tensor:
        shared_values = isinstance(v, int)
        if isinstance(v, int):
            v = k[..., :v]
        out, lse, ctx.grouped, ctx.tma = _indexed_forward(q, k, v, indices, bias, scale, consume_scores, shared_values)
        ctx.save_for_backward(q, k, None if shared_values else v, indices, bias, out, lse)
        ctx.block_size = block_size
        ctx.scale = scale
        return out

    @staticmethod
    def backward(
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None, None, None, None, None]:
        (grad,) = grad_outputs
        q, k, v, indices, bias, out, lse = ctx.saved_tensors
        batch, seq, heads, dim = q.shape
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        if v is None:
            dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
            with torch.cuda.device(q.device):
                latent_gradients(q, k, indices, out, lse, grad, dq, dk, ctx.scale, ctx.block_size)
            return dq, dk.to(k.dtype), None, None, None, None, None, None
        value_dim = v.size(-1)
        group = heads // k.size(2)
        # Score gradients in fp16 can overflow before multiplication by the keys.
        grouped = ctx.grouped and q.dtype == torch.bfloat16
        wide = (
            grouped
            and not ctx.tma
            and seq >= _MIN_SPLIT_SEQUENCE
            and indices.size(-1) in {2048, 2051}
            and group == 4
            and dim == value_dim == 128
            and batch <= 65535 // _KEY_SPLITS
        )
        key_tiles = wide and ctx.block_size == 4 and batch == 1 and bias is None and seq < 2**31
        if wide and not key_tiles:
            # Each key split updates one KV head. Keep that head's gradient rows together.
            dk = torch.zeros((batch, k.size(2), seq, dim), device=k.device, dtype=torch.float32).transpose(1, 2)
            dv = torch.zeros_like(dk)
        else:
            dk = torch.zeros(k.shape, device=k.device, dtype=torch.float32)
            dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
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
            if key_tiles:
                key_tile_gradients(q, k, v, indices, out, lse, grad, dq, dk, dv, ctx.scale)
            elif wide:
                # Early causal queries share enough keys to amortize grouping their dK/dV contributions.
                prefix = min(seq, _KEY_TILE_PREFIX) if batch == 1 and bias is None and seq < 2**31 else 0
                if prefix:
                    rows = slice(None, prefix)
                    key_tile_gradients(
                        q[:, rows],
                        k,
                        v,
                        indices[:, rows],
                        out[:, rows],
                        lse[:, rows],
                        grad[:, rows],
                        dq[:, rows],
                        dk,
                        dv,
                        ctx.scale,
                        sort_indices=True,
                    )
                if prefix < seq:
                    _split_key_backward(q, k, v, dq, *args, first_query=prefix)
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
                    HEAD_MAJOR_GRAD=False,
                    SPLITS=1,
                )
            else:
                _launch(_backward_row, (seq, heads, batch), q, k, v, *args, dq)
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None, None, None, None


def indexed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | int,
    indices: torch.Tensor,
    bias: torch.Tensor | None,
    scale: float,
    *,
    block_size: int = 1,
    consume_scores: TeacherScores | None = None,
) -> torch.Tensor:
    """Computes attention over the selected key rows of each query.

    Args:
        q: Projected queries. Shape: ``(batch, seq_len, heads, head_dim)``.
        k: Projected keys. Shape: ``(batch, seq_len, kv_heads, head_dim)``.
        v: Projected values of shape ``(batch, seq_len, kv_heads, value_dim)``, or the number of leading
            key channels shared with the values in absorbed MLA.
        indices: Unique key indices per query, padded with ``-1``. Shape: ``(batch, seq_len, count)``.
        bias: Optional additive bias broadcast to ``(batch, heads, seq_len, seq_len)``.
        scale: Multiplier for the query-key dot product.
        block_size: Width of contiguous groups selected by the router, used to choose the backward kernel.
        consume_scores: Optional consumer of ephemeral teacher logit chunks on supported grouped kernels.

    Returns:
        Attention outputs. Shape: ``(batch, seq_len, heads, value_dim)``.

    Raises:
        ValueError: If the input shapes, devices, dtypes or bias are incompatible.
        RuntimeError: If deterministic algorithms are required for gradient accumulation.
    """
    if q.ndim != 4 or k.ndim != 4 or (isinstance(v, torch.Tensor) and v.ndim != 4) or indices.ndim != 3:
        raise ValueError(
            f"Expected rank-four queries, keys and values and rank-three indices, got q ({tuple(q.shape)}), "
            f"k ({tuple(k.shape)}), v ({v if isinstance(v, int) else tuple(v.shape)}) "
            f"and indices ({tuple(indices.shape)})."
        )
    value_width = v if isinstance(v, int) else None
    if isinstance(v, int):
        v = _value_prefix(k, v)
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
            "Expected q of shape (batch, seq_len, heads, head_dim), k of shape (batch, seq_len, kv_heads, head_dim), "
            "v of shape (batch, seq_len, kv_heads, value_dim) and indices of shape (batch, seq_len, count) with "
            f"heads divisible by kv_heads, got q ({tuple(q.shape)}), k ({tuple(k.shape)}), v ({tuple(v.shape)}) "
            f"and indices ({tuple(indices.shape)})."
        )
    if (
        q.dtype not in {torch.float16, torch.bfloat16}
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or indices.dtype not in {torch.int32, torch.int64}
        or not q.is_cuda
        or any(t.device != q.device for t in (k, v, indices))
    ):
        raise ValueError(
            "Expected fp16 or bf16 q, k and v and integer indices on the same CUDA device, got "
            f"q ({q.dtype}, {q.device}), k ({k.dtype}, {k.device}), v ({v.dtype}, {v.device}) "
            f"and indices ({indices.dtype}, {indices.device})."
        )
    if bias is not None:
        if bias.device != q.device or not bias.is_floating_point() or bias.requires_grad:
            raise ValueError(
                f"Expected a constant floating-point attention bias on the query device ({q.device}), got bias "
                f"({bias.dtype}, {bias.device}, requires_grad={bias.requires_grad})."
            )
        bias = bias.expand(batch, heads, seq, seq)
    if torch.are_deterministic_algorithms_enabled() and torch.is_grad_enabled():
        raise RuntimeError(
            "Indexed attention gradient accumulation requires atomic additions. "
            "Call torch.use_deterministic_algorithms(False) or run without gradients."
        )

    with torch.cuda.device(q.device):
        shared = (
            value_width == 512
            and dim == 576
            and heads == 16
            and k.size(2) == 1
            and bias is None
            and q.dtype == torch.bfloat16
            and torch.version.hip is None
            and torch.cuda.get_device_capability(q.device) == (9, 0)
        )
        return _IndexedAttention.apply(
            q, k, value_width if shared else v, indices.contiguous(), bias, scale, block_size, consume_scores
        )
