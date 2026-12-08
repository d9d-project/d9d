import pytest
import torch
from d9d_kernel.compressed import compressed_attention, compressed_indexer_kl, select_compressed_blocks
from torch.testing import assert_close

from d9d_kernel_dev.compare import GRAD_RTOL, ROW_RTOL, assert_rows_close, reference_leaves
from d9d_kernel_dev.compressed.reference_impl import (
    compressed_attention_torch,
    compressed_indexer_kl_torch,
    compressed_scores_torch,
)


def _selected_blocks(batch: int, seq: int, ratio: int, count: int, device: torch.device) -> torch.Tensor:
    """Picks up to ``count`` distinct completed compressed rows of each query in random order, padded with ``-1``."""
    blocks = seq // ratio
    complete = torch.arange(blocks, device=device) < (torch.arange(seq, device=device)[:, None] + 1) // ratio
    scores = torch.rand(batch, seq, blocks, device=device).masked_fill(~complete, -1.0)
    values, ids = scores.topk(min(count, blocks), dim=-1)
    ids = ids.masked_fill(values < 0, -1)
    return ids[..., torch.randperm(ids.size(-1), device=device)].int()


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"), [pytest.param("cpu", torch.float32, id="cpu"), pytest.param("cuda", torch.bfloat16, id="cuda")]
)
@pytest.mark.parametrize(
    ("ratio", "seq", "window", "count"),
    [
        # CSA: overlapping four-token windows, routed by the indexer.
        pytest.param(4, 61, 8, 3, id="csa"),
        pytest.param(4, 61, 8, None, id="csa-all-rows"),
        # HCA: 128-token windows, all completed rows.
        pytest.param(128, 2 * 128 + 37, 128, None, id="hca"),
        pytest.param(128, 2 * 128 + 37, 3, None, id="hca-short-window"),
    ],
)
@pytest.mark.parametrize("sink_kind", ["learned", "disabled"])
def test_compressed_attention(device, dtype, ratio, seq, window, count, sink_kind):
    batch, heads, dim = 2, 3, 64
    q = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype, requires_grad=True)
    local = torch.randn(batch, seq, dim, device=device, dtype=dtype, requires_grad=True)
    compressed = torch.randn(batch, seq // ratio, dim, device=device, dtype=dtype, requires_grad=True)
    sink = (
        torch.randn(heads, device=device) if sink_kind == "learned" else torch.full((heads,), -torch.inf, device=device)
    )
    sink.requires_grad_()
    ids = None if count is None else _selected_blocks(batch, seq, ratio, count, torch.device(device))

    out = compressed_attention(q, local, compressed, ids, sink, window, ratio)
    references = (*reference_leaves(q, local, compressed), sink.detach().clone().requires_grad_())
    expected = compressed_attention_torch(*references[:3], ids, references[3], window, ratio)
    assert out.dtype == dtype
    assert_rows_close(out, expected, ROW_RTOL[dtype])

    grad = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, (q, local, compressed, sink), grad)
    expected_grads = torch.autograd.grad(expected, references, grad.float())
    for actual, reference in zip(actual_grads[:3], expected_grads[:3], strict=True):
        assert_rows_close(actual, reference, GRAD_RTOL[dtype], row_dims=1)
    if sink_kind == "learned":
        assert_rows_close(actual_grads[3][None], expected_grads[3][None], GRAD_RTOL[dtype], row_dims=1)
    else:
        assert torch.count_nonzero(actual_grads[3]) == 0


@pytest.mark.local
def test_compressed_attention_long_rows():
    # From 65536 tokens, H100 attends to the HCA prefix of each query chunk with dense tiles.
    seq, heads, dim, ratio = 65536 + 7, 16, 512, 128
    if torch.cuda.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("Requires 16 GiB of free GPU memory.")
    q = torch.randn(1, seq, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    local = torch.randn(1, seq, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    compressed = torch.randn(1, seq // ratio, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sink = torch.randn(heads, device="cuda", requires_grad=True)
    # Rows at window, compressed-row and chunk boundaries, and a random sample.
    edges = [0, 126, 127, 128, 254, 255, 256, 4094, 4095, 4096, 4097, 32767, 32768, 65535, 65536, seq - 1]
    rows = torch.cat((torch.tensor(edges), torch.randperm(seq)[:16])).unique().cuda()

    out = compressed_attention(q, local, compressed, None, sink, ratio, ratio)
    references = (*reference_leaves(q, local, compressed), sink.detach().clone().requires_grad_())
    expected = compressed_attention_torch(*references[:3], None, references[3], ratio, ratio, rows)
    assert_rows_close(out[:, rows], expected, ROW_RTOL[torch.bfloat16])

    grad = torch.zeros_like(out)
    grad[:, rows] = torch.randn_like(grad[:, rows])
    actual_grads = torch.autograd.grad(out, (q, local, compressed, sink), grad)
    expected_grads = torch.autograd.grad(expected, references, grad[:, rows].float())
    # Only the sampled queries have a query gradient.
    assert_rows_close(actual_grads[0][:, rows], expected_grads[0][:, rows], GRAD_RTOL[torch.bfloat16], row_dims=1)
    for actual, reference in zip(actual_grads[1:3], expected_grads[1:3], strict=True):
        assert_rows_close(actual, reference, GRAD_RTOL[torch.bfloat16], row_dims=1)
    # The sink gradients of all heads form one row.
    assert_rows_close(actual_grads[3][None], expected_grads[3][None], GRAD_RTOL[torch.bfloat16], row_dims=1)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        pytest.param("cpu", torch.float32, id="cpu"),
        pytest.param("cuda", torch.float32, id="cuda-eager"),
        # The bf16 index projections use the fused KL reducer.
        pytest.param("cuda", torch.bfloat16, id="cuda-fused"),
    ],
)
@pytest.mark.parametrize("count", [1, 5])
def test_compressed_indexer_kl(device, dtype, count):
    batch, seq, ratio, window, heads, index_heads, dim, index_dim = 2, 70, 4, 6, 4, 3, 32, 16
    qi = torch.randn(batch, seq, index_heads, index_dim, device=device, dtype=dtype, requires_grad=True)
    ki = torch.randn(batch, seq // ratio, index_dim, device=device, dtype=dtype, requires_grad=True)
    gates = torch.randn(batch, seq, index_heads, device=device, dtype=dtype, requires_grad=True)
    main_q = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype)
    local = torch.randn(batch, seq, dim, device=device, dtype=dtype)
    compressed = torch.randn(batch, seq // ratio, dim, device=device, dtype=dtype)
    sink = torch.randn(heads, device=device)
    # The first queries have no completed row yet and contribute zero.
    ids = _selected_blocks(batch, seq, ratio, count, torch.device(device))

    actual = compressed_indexer_kl(qi, ki, gates, ids, main_q, local, compressed, sink, window)
    references = reference_leaves(qi, ki, gates)
    expected = compressed_indexer_kl_torch(*references, ids, main_q, local, compressed, sink, window)
    assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    for result, reference in zip(
        torch.autograd.grad(actual, (qi, ki, gates)), torch.autograd.grad(expected, references), strict=True
    ):
        assert_rows_close(result, reference, GRAD_RTOL[dtype], row_dims=1)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"), [pytest.param("cpu", torch.float32, id="cpu"), pytest.param("cuda", torch.bfloat16, id="cuda")]
)
@pytest.mark.parametrize(("ratio", "count"), [(4, 5), (4, 1000), (128, 2)])
@pytest.mark.parametrize("with_bounds", [False, True])
def test_select_compressed_blocks(device, dtype, ratio, count, with_bounds):
    batch, seq, heads, dim = 2, 3 * 128 + 41, 4, 32
    q = torch.randn(batch, seq, heads, dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq // ratio, dim, device=device, dtype=dtype)
    gates = torch.randn(batch, seq, heads, device=device, dtype=dtype)
    bounds = None
    if with_bounds:
        # Packed documents: each query sees the completed rows of its own document.
        complete = (torch.arange(seq, device=device) + 1) // ratio
        lo = torch.where(torch.arange(seq, device=device) < seq // 2, 0, (seq // 2) // ratio)
        bounds = (lo, complete)

    ids = select_compressed_blocks(q, k, gates, count, ratio, bounds=bounds)

    width = min(count, k.size(1))
    assert ids.dtype == torch.int32
    assert ids.shape == (batch, seq, width)
    scores = compressed_scores_torch(q, k, gates, ratio, bounds)
    best = scores.topk(width).values
    picked = scores.gather(-1, ids.long().clamp_min(0)).masked_fill(ids < 0, -torch.inf)
    assert_close(picked.sort(descending=True).values, best, rtol=1e-4, atol=1e-4)
    ordered = ids.sort().values
    assert ((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] < 0)).all(), "Duplicate rows"
