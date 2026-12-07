from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from d9d_kernel.dsa import IndexedKeys, indexed_attention
from d9d_kernel.dsa.attention import TeacherScores
from d9d_kernel.dsa.pooled_scores import pooled_teacher_logits
from d9d_kernel.dsa.scores import causal_index_scores, grouped_causal_topk
from d9d_kernel.dsa.selected_kl import selected_kl, stream_selected_kl
from d9d_kernel.dsa.selected_scores import selected_dots
from torch.testing import assert_close

from d9d_kernel_dev.compare import GRAD_RTOL, ROW_RTOL, assert_rows_close, reference_leaves
from d9d_kernel_dev.dsa.reference_impl import (
    index_scores_torch,
    indexed_attention_torch,
    pooled_teacher_logits_torch,
    selected_dots_torch,
    selected_kl_torch,
)


def _random_selection(batch: int, seq: int, count: int, candidates: int, device: torch.device) -> torch.Tensor:
    """Picks ``count`` distinct keys among the first ``candidates`` for each query, padding the rest with ``-1``.

    Row 0 has no key, and row 1 has a single key.
    """
    picked = torch.rand(batch, seq, candidates, device=device).topk(min(count, candidates)).indices
    if count > candidates:
        ids = torch.full((batch, seq, count), -1, device=device, dtype=torch.int64)
        # Spread the keys over all slots, so that every tile of slots holds some.
        ids[..., torch.linspace(0, count - 1, candidates, device=device).long()] = picked
    else:
        ids = picked
    ids[:, 0] = -1
    ids[:, 1] = ids[:, 1].where(ids[:, 1] == ids[:, 1].amax(-1, keepdim=True), -1)
    return ids.int()


@pytest.mark.local
@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim", "value_dim"),
    [
        pytest.param(4, 4, 192, 128, id="mha"),
        pytest.param(12, 3, 64, 40, id="gqa"),
        pytest.param(67, 1, 32, 16, id="mqa-many-heads"),
        pytest.param(64, 1, 384, 256, id="mqa-wide"),
        # Absorbed MLA: the values are the leading 512 channels of the 576-channel keys.
        pytest.param(16, 1, 576, None, id="mla-shared-values"),
    ],
)
@pytest.mark.parametrize("count", [35, 2051])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_indexed_attention(heads, kv_heads, dim, value_dim, count, dtype, with_bias):
    batch, seq, device = 2, 73, torch.device("cuda")
    q = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq, kv_heads, dim, device=device, dtype=dtype)
    # A strided view of wider values.
    v = (
        512
        if value_dim is None
        else torch.randn(batch, seq, kv_heads, 2 * value_dim, device=device, dtype=dtype)[..., :value_dim]
    )
    # The last token is never selected. The kernel must not read it.
    k[:, -1] = torch.nan
    if not isinstance(v, int):
        v[:, -1] = torch.nan
    ids = _random_selection(batch, seq, count, seq - 1, device)
    bias = None
    if with_bias:
        bias = torch.randn(batch, heads, 1, seq, device=device, dtype=torch.float64)
        bias[:, 0] = -torch.inf
    tensors = (q, k) if isinstance(v, int) else (q, k, v)
    inputs = tuple(t.requires_grad_() for t in tensors)
    references = reference_leaves(*tensors)
    # Shared values are a width, not a tensor.
    value = v if isinstance(v, int) else references[2]

    out = indexed_attention(q, k, v, ids, bias, dim**-0.5)
    expected = indexed_attention_torch(*references[:2], value, ids, bias, dim**-0.5)
    assert out.dtype == dtype
    assert_rows_close(out, expected, ROW_RTOL[dtype])

    grad = torch.randn_like(out).transpose(0, 1).contiguous().transpose(0, 1)
    actual_grads = torch.autograd.grad(out, inputs, grad)
    expected_grads = torch.autograd.grad(expected, references, grad.float())
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        assert_rows_close(actual, reference, GRAD_RTOL[dtype])


def _causal_ids(seq: int, count: int, device: torch.device) -> torch.Tensor:
    """Picks up to ``count`` distinct causal keys of each query, spread over its whole history, in random order."""
    positions = torch.arange(seq, device=device)[:, None]
    step = (positions // count).clamp_min(1)
    ids = positions - torch.arange(count, device=device) * step - (torch.rand(seq, count, device=device) * step).long()
    ids = ids.masked_fill(ids < 0, -1).int()
    for start in range(0, seq, 8192):
        rows = ids[start : start + 8192]
        rows.copy_(rows.gather(-1, torch.rand(rows.shape, device=device).argsort(-1)))
    return ids[None]


def _spread_heads(x: torch.Tensor) -> torch.Tensor:
    """Copies ``x`` of one row into a view whose heads are ``2**31`` elements apart."""
    _, seq, heads, dim = x.shape
    storage = x.new_empty((heads - 1) * 2**31 + seq * dim)
    view = storage.as_strided(x.shape, (0, dim, 2**31, 1))
    view.copy_(x)
    return view


def _block_ids(seq: int, blocks: int, device: torch.device) -> torch.Tensor:
    """Picks up to ``blocks`` distinct complete four-token blocks and the visible tail of each query.

    This is the layout of Qwen sparse attention: ``4 * blocks`` block tokens followed by three tail slots.
    """
    positions = torch.arange(seq, device=device)[:, None]
    closed = (positions + 1) // 4
    step = (closed // blocks).clamp_min(1)
    first = (
        closed - 1 - torch.arange(blocks, device=device) * step - (torch.rand(seq, blocks, device=device) * step).long()
    )
    for start in range(0, seq, 8192):
        rows = first[start : start + 8192]
        rows.copy_(rows.gather(-1, torch.rand(rows.shape, device=device).argsort(-1)))
    tokens = (first[..., None] * 4 + torch.arange(4, device=device)).masked_fill(first[..., None] < 0, -1).flatten(1)
    tail = closed * 4 + torch.arange(3, device=device)
    return torch.cat((tokens, tail.masked_fill(tail > positions, -1)), -1).int()[None]


@pytest.mark.local
@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim", "value_dim", "selection", "block_size", "wide_strides"),
    [
        # Long rows with 2048 keys use the split-key backward after a key-tiled prefix.
        pytest.param(8, 2, 128, 128, "tokens", 1, False, id="split-keys"),
        # The four-token blocks of Qwen sparse attention use key tiles over the whole row.
        pytest.param(8, 2, 128, 128, "blocks", 4, False, id="key-tiles"),
        # Absorbed MLA with KPool blocks accumulates the shared key gradients by key range.
        pytest.param(16, 1, 576, None, "blocks", 4, False, id="mla-key-bands"),
        # Keys and values whose second head starts beyond the int32 range of element offsets.
        pytest.param(8, 2, 128, 128, "tokens", 1, True, id="split-keys-64-bit-strides"),
        pytest.param(8, 2, 128, 128, "blocks", 4, True, id="key-tiles-64-bit-strides"),
    ],
)
def test_indexed_attention_long_rows(heads, kv_heads, dim, value_dim, selection, block_size, wide_strides):
    if torch.cuda.mem_get_info()[0] < (28 if wide_strides else 16) * 2**30:
        pytest.skip("Requires 16 GiB of free GPU memory, or 28 GiB with 64-bit strides.")
    seq, device, dtype = 65536 + 37, torch.device("cuda"), torch.bfloat16
    q = torch.randn(1, seq, heads, dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, seq, kv_heads, dim, device=device, dtype=dtype)
    v = 512 if value_dim is None else torch.randn_like(k[..., :value_dim])
    if wide_strides:
        k, v = _spread_heads(k), _spread_heads(v)
    k = k.requires_grad_()
    v = v if isinstance(v, int) else v.requires_grad_()
    ids = _causal_ids(seq, 2048, device) if selection == "tokens" else _block_ids(seq, 512, device)
    # The cotangent is nonzero on a sample of rows only. The reference then needs the forward of these rows alone,
    # while the kernel still runs its whole backward.
    edges = [0, 1, 2, 3, 4, 5, 2047, 2048, 2049, 8191, 8192, 32767, 32768, 32769, 65535, 65536, seq - 1]
    rows = torch.cat((torch.tensor(edges), torch.randperm(seq)[:15])).unique().to(device)
    inputs = (q, k) if isinstance(v, int) else (q, k, v)
    references = reference_leaves(*inputs)
    value = v if isinstance(v, int) else references[2]

    out = indexed_attention(q, k, v, ids, None, dim**-0.5, block_size=block_size)
    expected = indexed_attention_torch(*references[:2], value, ids, None, dim**-0.5, rows)
    assert_rows_close(out[:, rows], expected, ROW_RTOL[dtype])

    grad = torch.zeros_like(out)
    grad[:, rows] = torch.randn_like(grad[:, rows])
    actual_grads = torch.autograd.grad(out, inputs, grad)
    expected_grads = torch.autograd.grad(expected, references, grad[:, rows].float())
    # Only the sampled queries have a query gradient.
    assert_rows_close(actual_grads[0][:, rows], expected_grads[0][:, rows], GRAD_RTOL[dtype])
    for actual, reference in zip(actual_grads[1:], expected_grads[1:], strict=True):
        assert_rows_close(actual, reference, GRAD_RTOL[dtype])


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "seq", "count", "value_dim", "bias_shape"),
    [
        # The eager fallback: CPU inputs, or a bias that needs a gradient.
        pytest.param("cpu", torch.float64, 9, 4, 3, None, id="cpu"),
        pytest.param("cpu", torch.float64, 9, 4, 3, (), id="cpu-scalar-bias"),
        pytest.param("cpu", torch.float64, 9, 4, 3, (9,), id="cpu-key-bias"),
        pytest.param("cpu", torch.float64, 9, 4, 3, (1, 4, 1, 9), id="cpu-head-bias"),
        pytest.param("cpu", torch.float64, 9, 4, 3, (2, 1, 9, 1), id="cpu-query-bias"),
        pytest.param("cuda", torch.bfloat16, 40, 7, 128, (2, 4, 1, 40), id="cuda-bias-with-grad"),
        # Dense selections on H100 run fused dense SDPA with a mask.
        pytest.param("cuda", torch.bfloat16, 128, 64, 128, None, id="cuda-dense"),
        pytest.param("cuda", torch.bfloat16, 128, 64, None, None, id="cuda-dense-shared-values"),
        pytest.param("cuda", torch.bfloat16, 128, 16, 96, None, id="cuda-sparse"),
    ],
)
@pytest.mark.parametrize("is_causal", [False, True])
def test_indexed_keys_attend(device, dtype, seq, count, value_dim, bias_shape, is_causal):
    batch, heads, kv_heads = 2, 4, 2
    dim = 4 if device == "cpu" else 128
    q = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq, kv_heads, dim, device=device, dtype=dtype, requires_grad=True)
    v = dim if value_dim is None else torch.randn(batch, seq, kv_heads, value_dim, device=device, dtype=dtype)
    bias = None if bias_shape is None else torch.randn(bias_shape, device=device, dtype=torch.float64)
    ids = _random_selection(batch, seq, count, seq, torch.device(device))
    tensors = (q, k) if isinstance(v, int) else (q, k, v.requires_grad_())
    differentiable = tensors if bias is None else (*tensors, bias.requires_grad_())

    out = IndexedKeys(ids, bias).attend(q, k, v, dim**-0.5, is_causal=is_causal)

    references = reference_leaves(*tensors)
    ref_bias = None if bias is None else bias.detach().requires_grad_()
    causal = ids.masked_fill(ids > torch.arange(seq, device=device)[:, None], -1) if is_causal else ids
    value = v if isinstance(v, int) else references[2]
    expected = indexed_attention_torch(*references[:2], value, causal, ref_bias, dim**-0.5)
    assert_rows_close(out, expected, ROW_RTOL[dtype])

    grad = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, differentiable, grad)
    expected_grads = torch.autograd.grad(
        expected, references if ref_bias is None else (*references, ref_bias), grad.to(expected.dtype)
    )
    for actual, reference in zip(actual_grads[: len(tensors)], expected_grads[: len(tensors)], strict=True):
        assert_rows_close(actual, reference, GRAD_RTOL[dtype], row_dims=1)
    if bias is not None:
        # A bias that is constant over the keys of a query has a zero gradient, and the eager fallback returns
        # its float64 rounding noise.
        assert_close(actual_grads[-1].to(torch.float64), expected_grads[-1], rtol=GRAD_RTOL[dtype], atol=1e-10)


@pytest.mark.local
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hot_key_gradients_accumulate_in_float32(device, dtype):
    # Every query selects key 0. Its gradient sums 4096 contributions, which a half-precision accumulator loses.
    seq = 4096
    q = torch.randn(1, seq, 4, 64, device=device, dtype=dtype, requires_grad=True)
    k, v = (torch.randn(1, seq, 1, 64, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
    ids = torch.stack((torch.zeros(seq, dtype=torch.int64), torch.arange(seq)), -1)
    ids[0, 1] = -1
    ids = ids[None].int().to(device)
    out = IndexedKeys(ids, None).attend(q, k, v, 64**-0.5)
    references = reference_leaves(q, k, v)
    expected = indexed_attention_torch(*references, ids, None, 64**-0.5)
    grad = torch.randn_like(out)
    for actual, reference in zip(
        torch.autograd.grad(out, (k, v), grad), torch.autograd.grad(expected, references[1:], grad.float()), strict=True
    ):
        assert_rows_close(actual[:, :1], reference[:, :1], ROW_RTOL[dtype])


@pytest.mark.local
def test_fp16_large_score_gradients_stay_finite():
    # The score gradients dP = dO . v reach 2**17 here, beyond the fp16 range of 65504.
    q = torch.full((1, 2, 4, 16), 0.01, dtype=torch.float16, device="cuda", requires_grad=True)
    k = torch.tensor([0.001, -0.001], device="cuda", dtype=q.dtype).view(1, 2, 1, 1).expand(1, 2, 1, 16)
    v = torch.tensor([8.0, -8.0], device="cuda", dtype=q.dtype).view(1, 2, 1, 1).expand(1, 2, 1, 16)
    k, v = k.contiguous().requires_grad_(), v.contiguous().requires_grad_()
    ids = torch.arange(2, device="cuda").expand(1, 2, 2).int()
    out = indexed_attention(q, k, v, ids, None, 1.0)
    references = reference_leaves(q, k, v)
    expected = indexed_attention_torch(*references, ids, None, 1.0)
    grad = torch.full_like(out, 8192)
    for actual, reference in zip(
        torch.autograd.grad(out, (q, k, v), grad), torch.autograd.grad(expected, references, grad.float()), strict=True
    ):
        assert_rows_close(actual, reference, GRAD_RTOL[torch.float16])


class _FixedLoss:
    """A recorder whose loss is a constant."""

    def consume(self, teacher: torch.Tensor, start: int) -> None:
        pass

    def finish(self) -> torch.Tensor:
        return torch.tensor(7.0)


@pytest.mark.local
def test_teacher_scores_reject_projections_changed_in_place():
    # A hook that updates the teacher projections in place after the attention call makes the recorded logits stale.
    teacher = TeacherScores(_FixedLoss(), 1)
    query, key = torch.zeros(3), torch.ones(3)
    assert teacher.begin(query, key)
    query.add_(1)
    assert teacher.loss(query, key) is None

    teacher = TeacherScores(_FixedLoss(), 1)
    assert teacher.begin(query, key)
    assert torch.equal(teacher.loss(query, key), torch.tensor(7.0))


@pytest.mark.local
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_selected_dots(device):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    batch, rows, seq, heads, kv_heads, dim = 2, 19, 37, 8, 2, 48
    q = torch.randn(batch, rows, heads, dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq, kv_heads, dim, device=device, dtype=dtype, requires_grad=True)
    ids = torch.randint(-1, seq + 1, (batch, rows, 29), device=device)
    out = selected_dots(q, k, ids)
    references = reference_leaves(q, k)
    expected = selected_dots_torch(*references, ids)
    assert out.dtype == torch.float32
    assert_close(out, expected, rtol=1e-4, atol=1e-4)
    grad = torch.randn_like(out)
    for actual, reference in zip(
        torch.autograd.grad(out, (q, k), grad), torch.autograd.grad(expected, references, grad), strict=True
    ):
        assert_rows_close(actual, reference, ROW_RTOL[dtype])


@pytest.mark.local
@pytest.mark.parametrize(
    ("heads", "start", "rows", "width", "ratio"),
    [
        pytest.param(8, 0, 147, 147, 1, id="first-rows"),
        pytest.param(8, 171, 147, 318, 1, id="partial-tiles"),
        pytest.param(3, 2011, 37, 2048, 1, id="few-heads"),
        pytest.param(3, 513, 15, 133, 4, id="compressed-few-heads"),
        pytest.param(8, 513, 15, 133, 4, id="compressed"),
        pytest.param(8, 0, 300, 75, 4, id="compressed-first-rows"),
    ],
)
@pytest.mark.parametrize("scale", [None, 1.0])
def test_causal_index_scores(heads, start, rows, width, ratio, scale):
    seq = start + rows + 5
    q = torch.randn(2, seq, heads, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, max(width, seq // ratio), 32, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(2, seq, heads, device="cuda", dtype=torch.bfloat16)
    actual = causal_index_scores(q, k, weights, start, rows, key_count=width, compression_ratio=ratio, scale=scale)
    expected = index_scores_torch(q, k, weights, start, rows, width, ratio, scale)
    assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.local
@pytest.mark.parametrize(
    ("start", "rows", "count"),
    [
        pytest.param(0, 147, 11, id="first-rows"),
        pytest.param(171, 147, 11, id="offset"),
        pytest.param(2011, 37, 32, id="wide-prefix"),
        pytest.param(32768, 9, 2048, id="long-prefix"),
    ],
)
@pytest.mark.parametrize("aligned", [True, False])
def test_grouped_causal_topk(start, rows, count, aligned):
    batch, width = 2, start + rows
    seq = width + 5
    q = torch.randn(batch, seq, 8, 64, device="cuda", dtype=torch.bfloat16)
    if not aligned:
        q = q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q)
    k = torch.randn(batch, seq, 64, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(batch, seq, 8, device="cuda", dtype=torch.bfloat16)

    ids = grouped_causal_topk(q, k, weights, start, rows, width, count)

    assert ids.dtype == torch.int32
    assert ids.shape == (batch, rows, count)
    positions = torch.arange(start, width, device=q.device)[:, None]
    assert ((ids >= -1) & (ids <= positions)).all()
    ordered = ids.sort().values
    assert ((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] < 0)).all(), "Duplicate keys"
    scores = index_scores_torch(q, k, weights, start, rows, width)
    best = scores.topk(count).values
    picked = scores.gather(-1, ids.long().clamp_min(0)).masked_fill(ids < 0, -torch.inf)
    assert_close(picked.sort(descending=True).values, best, rtol=1e-4, atol=1e-5)


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_selected_kl(dtype):
    # Two KV heads of the teacher; a mask that hides half the heads, padding with -1 and with an out-of-range key,
    # repeated keys, and a query without keys.
    batch, chunk, seq, heads, index_heads, count, dim = 2, 3, 73, 32, 35, 1025, 16
    q = torch.randn(batch, chunk, index_heads, dim, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq, dim, device="cuda", dtype=dtype, requires_grad=True)
    gates = torch.randn(batch, index_heads, chunk, device="cuda", dtype=dtype).transpose(1, 2).requires_grad_()
    teacher_q = torch.randn(batch, chunk, heads, dim, device="cuda", dtype=dtype) * 10
    teacher_k = torch.randn(batch, seq, 2, dim, device="cuda", dtype=dtype)
    ids = torch.randint(seq, (batch, chunk, count), device="cuda")
    ids[..., ::3] = seq
    ids[..., 1::7] = -1
    ids[:, 0] = -1
    bias = torch.randn(batch, heads, chunk, seq, device="cuda")
    bias[:, ::2] = -torch.inf

    actual = selected_kl(q, k, gates, ids, teacher_q, teacher_k, bias, 0.25)
    references = reference_leaves(q, k, gates)
    expected = selected_kl_torch(*references, ids, teacher_q, teacher_k, bias, 0.25)
    assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for result, reference in zip(
        torch.autograd.grad(actual, (q, k, gates)), torch.autograd.grad(expected, references), strict=True
    ):
        assert_rows_close(result, reference, GRAD_RTOL[dtype], row_dims=1)


@pytest.mark.local
@pytest.mark.parametrize("chunk", [64, 300])
@pytest.mark.parametrize("batch", [1, 2])
def test_stream_selected_kl(chunk, batch):
    seq, heads, index_heads, dim = 300, 8, 4, 32
    q = torch.randn(batch, seq, index_heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(batch, seq, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gates = torch.randn(batch, seq, index_heads, device="cuda", dtype=torch.float32, requires_grad=True)
    teacher_q = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16)
    teacher_k = torch.randn(batch, seq, 2, dim, device="cuda", dtype=torch.bfloat16)
    ids = _causal_ids(seq, 128, torch.device("cuda")).expand(batch, -1, -1).contiguous()

    actual = stream_selected_kl(q, k, gates, ids, teacher_q, teacher_k, 0.5, chunk)
    references = reference_leaves(q, k, gates)
    expected = selected_kl_torch(*references, ids, teacher_q, teacher_k, None, 0.5) / (batch * seq)
    assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    for result, reference in zip(
        torch.autograd.grad(actual, (q, k, gates)), torch.autograd.grad(expected, references), strict=True
    ):
        assert_rows_close(result, reference, GRAD_RTOL[torch.bfloat16], row_dims=1)


@pytest.mark.local
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_pooled_teacher_logits(index_dtype):
    rows, seq, heads, dim = 67, 41, 16, 192
    # Strided projections, as sliced from a fused projection.
    q, k = (torch.randn(1, n, heads, 2 * dim, device="cuda", dtype=torch.bfloat16)[..., ::2] for n in (rows, seq))
    starts = torch.tensor([1, 5, 11, 15, 23, 31, 37], device="cuda")
    ids = torch.randint(-1, starts.numel(), (1, rows, 9), device="cuda", dtype=index_dtype)
    ids[:, 0] = -1
    ids[:, 1, :4] = ids.new_tensor([0, 0, 1, 6])
    actual = pooled_teacher_logits(q, k, ids, starts, 0.125)
    assert_close(actual, pooled_teacher_logits_torch(q, k, ids, starts, 0.125), rtol=1e-4, atol=1e-4)


@pytest.mark.local
def test_bias_with_head_stride_beyond_int32():
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        pytest.skip("Requires 12 GiB of free GPU memory.")
    stride = 2**30
    storage = torch.zeros(5 * stride + 2, device="cuda", dtype=torch.bfloat16)
    # A wrapped 32-bit offset would read the zeros at the start of the storage instead.
    bias = storage[2 * stride :].as_strided((1, 4, 1, 2), (0, stride, 0, 1))
    bias[..., 0] = torch.arange(1, 5, device="cuda").view(1, 4, 1)
    q = torch.randn(1, 2, 4, 16, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, 2, 1, 16, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    ids = torch.arange(2, device="cuda").expand(1, 2, 2)
    assert_rows_close(
        indexed_attention(q, k, v, ids, bias, 1.0),
        indexed_attention_torch(q, k, v, ids, bias, 1.0),
        ROW_RTOL[torch.bfloat16],
    )
    gates = torch.ones(1, 2, 1, device="cuda", dtype=torch.bfloat16)
    args = q[:, :, :1], k.squeeze(2), gates, ids, q, k
    assert_close(selected_kl(*args, bias, 1.0), selected_kl_torch(*args, bias, 1.0), rtol=1e-4, atol=1e-5)


@pytest.mark.local
@pytest.mark.parametrize("capture", [False, True], ids=["concurrent-streams", "cuda-graph"])
def test_first_launch(capture):
    # The first call of a shape tunes the launch configuration. It must also work on side streams and in a graph.
    def run(seq: int) -> None:
        with torch.cuda.stream(torch.cuda.Stream()):
            q, k, v, grad = torch.randn(4, 1, seq, 1, 32, dtype=torch.bfloat16, device="cuda").unbind()
            inputs = tuple(t.requires_grad_() for t in (q, k, v))
            ids = _causal_ids(seq, seq // 2, q.device)

            def step() -> tuple[torch.Tensor, ...]:
                out = indexed_attention(*inputs, ids, None, 32**-0.5)
                return out, *torch.autograd.grad(out, inputs, grad)

            if capture:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = step()
                graph.replay()
            else:
                result = step()
            references = reference_leaves(*inputs)
            expected = indexed_attention_torch(*references, ids, None, 32**-0.5)
            expected_all = (expected, *torch.autograd.grad(expected, references, grad.float()))
            for actual, reference in zip(result, expected_all, strict=True):
                assert_rows_close(actual, reference, GRAD_RTOL[torch.bfloat16])

    if capture:
        run(57)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, (59, 61)))
