import pytest
import torch
from d9d_kernel.qsa import block_scores
from d9d_kernel.qsa.kl import selected_block_kl
from d9d_kernel.qsa.routing import expand_block_tokens, select_blocks
from torch.testing import assert_close

from d9d_kernel_dev.compare import GRAD_RTOL, assert_rows_close, reference_leaves
from d9d_kernel_dev.qsa.reference_impl import block_scores_torch, expand_block_tokens_torch, selected_block_kl_torch


def _segments(seq: int, cuts: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the complete four-token blocks ``[lo, hi)`` that each query of packed documents may select.

    Blocks restart at each document start in ``cuts``, so document ``i`` owns blocks from ``sum(len_j // 4)``.
    """
    lo, hi = torch.empty(seq, dtype=torch.int32), torch.empty(seq, dtype=torch.int32)
    offset = 0
    for first, last in zip([0, *cuts], [*cuts, seq], strict=True):
        local = torch.arange(last - first)
        lo[first:last] = offset
        hi[first:last] = offset + (local + 1) // 4
        offset += (last - first) // 4
    return lo.to(device), hi.to(device)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"), [pytest.param("cpu", torch.float32, id="cpu"), pytest.param("cuda", torch.bfloat16, id="cuda")]
)
@pytest.mark.parametrize(("heads", "dim"), [(3, 32), (4, 128)])
@pytest.mark.parametrize(("start", "rows"), [(0, 301), (157, 61)])
def test_block_scores(device, dtype, heads, dim, start, rows):
    seq = 301
    q = torch.randn(2, seq, heads, dim, device=device, dtype=dtype)
    k = torch.randn(2, seq // 4, dim, device=device, dtype=dtype)
    lo, hi = _segments(seq, [117], torch.device(device))
    width = hi[start : start + rows].max().item()
    actual = block_scores(q, k, lo, hi, start, rows, width)
    expected = block_scores_torch(q, k, lo, hi, torch.arange(start, start + rows, device=device), width)
    assert_close(actual, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"), [pytest.param("cpu", torch.float32, id="cpu"), pytest.param("cuda", torch.bfloat16, id="cuda")]
)
@pytest.mark.parametrize(("seq", "count"), [(2403, 64), (2403, 1000)])
def test_select_blocks(device, dtype, seq, count):
    q = torch.randn(2, seq, 4, 128, device=device, dtype=dtype)
    k = torch.randn(2, seq // 4, 128, device=device, dtype=dtype)
    lo, hi = _segments(seq, [1001], torch.device(device))
    ids = select_blocks(q, k, lo, hi, count)
    _assert_top_blocks(ids, q, k, lo, hi, torch.arange(seq, device=device), min(count, k.size(1)))


@pytest.mark.local
def test_select_blocks_long_rows():
    # From 16384 blocks, H100 keeps the groups of eight blocks with the largest maxima before the exact top-k.
    # Two rows check the batch offsets of the candidate groups.
    seq, count = 65536 + 11, 512
    q = torch.randn(2, seq, 4, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, seq // 4, 128, device="cuda", dtype=torch.bfloat16)
    lo, hi = _segments(seq, [40000], q.device)
    ids = select_blocks(q, k, lo, hi, count)
    edges = [0, 3, 4, 2047, 2048, 39999, 40000, 40003, 40004, 65535, 65536, seq - 1]
    rows = torch.cat((torch.tensor(edges), torch.randperm(seq)[:64])).unique().cuda()
    _assert_top_blocks(ids[:, rows], q, k, lo, hi, rows, count)


def _assert_top_blocks(ids, q, k, lo, hi, rows, count):
    assert ids.dtype == torch.int32
    assert ids.shape == (q.size(0), len(rows), count)
    scores = block_scores_torch(q, k, lo, hi, rows, k.size(1))
    best = scores.topk(count).values
    picked = scores.gather(-1, ids.long().clamp_min(0)).masked_fill(ids < 0, -torch.inf)
    assert_close(picked.sort(descending=True).values, best, rtol=1e-4, atol=1e-3)
    ordered = ids.sort().values
    assert ((ordered[..., 1:] != ordered[..., :-1]) | (ordered[..., 1:] < 0)).all(), "Duplicate blocks"


def _qsa_layout(batch: int, seq: int, count: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Builds a routed layout of one document: block starts, selected blocks and the tail of each query.

    Returns:
        The first token of each complete block, (blocks,); up to ``count`` distinct blocks before each query in
        random order, padded with ``-1``, (batch, seq_len, count); and the visible tail tokens, ``-1`` for padding,
        (seq_len, 3).
    """
    positions = torch.arange(seq, device=device)[:, None]
    closed = (positions + 1) // 4
    scores = torch.rand(batch, seq, seq // 4, device=device)
    scores = scores.masked_fill(torch.arange(seq // 4, device=device) >= closed, -1.0)
    values, blocks = scores.topk(min(count, seq // 4), dim=-1)
    blocks = blocks.masked_fill(values < 0, -1).int()
    tail = closed * 4 + torch.arange(3, device=device)
    return torch.arange(seq // 4, device=device) * 4, blocks, tail.masked_fill(tail > positions, -1).int()


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "count"),
    [
        pytest.param("cpu", 7, id="cpu"),
        pytest.param("cuda", 7, id="cuda"),
        # The default budget of 2048 tokens runs the expansion kernel on H100.
        pytest.param("cuda", 512, id="cuda-qsa-budget"),
    ],
)
def test_expand_block_tokens(device, count):
    starts, blocks, tail = _qsa_layout(2, 4 * count + 301, count, torch.device(device))
    assert torch.equal(expand_block_tokens(blocks, starts, tail), expand_block_tokens_torch(blocks, starts, tail))


@pytest.mark.local
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("count", [3, 512])
def test_selected_block_kl(dtype, count):
    batch, seq, index_heads, heads, kv_heads, dim, teacher_dim = 2, 4 * count + 67, 3, 8, 2, 16, 32
    device = torch.device("cuda")
    starts, blocks, tail = _qsa_layout(batch, seq, count, device)
    tokens = expand_block_tokens_torch(blocks, starts, tail)
    # The fp32 kernel rounds the index dots to about 16 bits, so a dot near zero may land on the other side of the
    # ReLU kink. Positive keys and index heads of one sign keep every dot away from zero: the first head sees only
    # positive dots, the others only negative ones.
    signs = torch.tensor([1.0] + [-1.0] * (index_heads - 1), device=device)[:, None]
    q = (torch.randn(batch, seq, index_heads, dim, device=device).abs() * signs).to(dtype).requires_grad_()
    k = torch.randn(batch, seq // 4, dim, device=device).abs().to(dtype).requires_grad_()
    teacher_q = torch.randn(batch, seq, heads, teacher_dim, device=device, dtype=dtype)
    teacher_k = torch.randn(batch, seq, kv_heads, teacher_dim, device=device, dtype=dtype)

    actual = selected_block_kl(q, k, teacher_q, teacher_k, blocks, tokens, teacher_dim**-0.5)
    references = reference_leaves(q, k)
    expected = selected_block_kl_torch(*references, teacher_q, teacher_k, blocks, tokens, teacher_dim**-0.5)
    assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    for result, reference in zip(
        torch.autograd.grad(actual, (q, k)), torch.autograd.grad(expected, references), strict=True
    ):
        # The fp32 gradient kernel splits each operand into two bf16 halves, about 16 significant bits.
        rtol = 1e-4 if dtype == torch.float32 else GRAD_RTOL[dtype]
        assert_rows_close(result, reference, rtol, row_dims=1)
