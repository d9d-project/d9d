import pytest
import torch
from d9d_kernel.msa import select_blocks
from d9d_kernel.msa.attention import block_attention, supports_block_backward
from d9d_kernel.msa.scores import block_index_scores
from torch.testing import assert_close

from d9d_kernel_dev.compare import GRAD_RTOL, ROW_RTOL, assert_rows_close, reference_leaves
from d9d_kernel_dev.dsa.reference_impl import indexed_attention_torch, selected_dots_torch
from d9d_kernel_dev.msa.reference_impl import closed_block_scores_torch


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype"), [pytest.param("cpu", torch.float32, id="cpu"), pytest.param("cuda", torch.bfloat16, id="cuda")]
)
@pytest.mark.parametrize(
    ("heads", "dim", "block", "seq", "count"),
    [
        pytest.param(3, 32, 4, 61, 4, id="small-blocks"),
        pytest.param(3, 32, 4, 61, 100, id="all-blocks"),
        # Two KV groups of 128-dimensional index heads with 128-token blocks share one matrix product on H100.
        pytest.param(2, 128, 128, 9 * 128 + 50, 4, id="minimax"),
    ],
)
def test_select_blocks(device, dtype, heads, dim, block, seq, count):
    q = torch.randn(2, seq, heads, dim, device=device, dtype=dtype)
    k = torch.randn(2, seq, dim, device=device, dtype=dtype)

    ids = select_blocks(q, k, block, count)

    width = min(count, -(-seq // block))
    current = torch.arange(seq, device=device) // block
    assert ids.dtype == torch.int32
    assert ids.shape == (2, seq, heads, width)
    # The last slot is reserved for the query's own block.
    assert torch.equal(ids[..., -1], current[None, :, None].expand(2, -1, heads).int())
    scores = closed_block_scores_torch(q, k, block)
    best = scores.topk(width - 1).values
    picked = scores.gather(-1, ids[..., :-1].long().clamp_min(0)).masked_fill(ids[..., :-1] < 0, -torch.inf)
    assert_close(picked.sort(descending=True).values, best, rtol=1e-4, atol=1e-4)


def _router_tokens(seq: int, blocks: int, block: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds the router output: distinct closed blocks in random order, then the query's own partial block.

    Returns:
        The first token of each selected block, ``-1`` for padding, (1, seq_len, blocks), and the selected tokens,
        (1, seq_len, blocks * block), ``-1`` for padding and for the tokens after the query.
    """
    positions = torch.arange(seq, device=device)[:, None]
    current = positions // block
    candidates = torch.rand(seq, current.max().item() + 1, device=device)
    candidates = candidates.masked_fill(torch.arange(candidates.size(-1), device=device) >= current, -1.0)
    values, closed = candidates.topk(min(blocks - 1, candidates.size(-1)), dim=-1)
    closed = closed.masked_fill(values < 0, -1)
    first = torch.cat((closed * block, current * block), -1).masked_fill(torch.cat((closed, current), -1) < 0, -1)
    tokens = (first[..., None] + torch.arange(block, device=device)).masked_fill(first[..., None] < 0, -1)
    tokens = tokens.masked_fill(tokens > positions[..., None], -1)
    return first[None].int(), tokens.flatten(1)[None].int()


@pytest.mark.local
@pytest.mark.parametrize(
    ("device", "dtype", "block", "seq"),
    [
        pytest.param("cpu", torch.float32, 4, 37, id="cpu"),
        pytest.param("cuda", torch.bfloat16, 4, 37, id="cuda-small-blocks"),
        # 128-token blocks of one index head run the block kernel on H100.
        pytest.param("cuda", torch.bfloat16, 128, 5 * 128 + 19, id="cuda-minimax"),
    ],
)
def test_block_index_scores(device, dtype, block, seq):
    q = torch.randn(1, seq, 1, 128, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, seq, 128, device=device, dtype=dtype, requires_grad=True)
    _, ids = _router_tokens(seq, 3, block, torch.device(device))

    actual = block_index_scores(q, k, ids, block)
    references = reference_leaves(q, k)
    expected = selected_dots_torch(references[0], references[1].unsqueeze(2), ids).squeeze(2)
    assert_close(actual, expected, rtol=1e-4, atol=1e-3)
    # A strided cotangent, as from a transposed loss.
    grad = torch.randn(actual.transpose(1, 2).shape, device=device).transpose(1, 2)
    for result, reference in zip(
        torch.autograd.grad(actual, (q, k), grad), torch.autograd.grad(expected, references, grad), strict=True
    ):
        assert_rows_close(result, reference, ROW_RTOL[dtype], row_dims=1)


@pytest.mark.local
@pytest.mark.parametrize("seq", [3 * 128 + 5, 1024])
def test_block_attention(seq):
    q = torch.randn(1, seq, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = (torch.randn(1, seq, 1, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    if not supports_block_backward(q, k, v, 128):
        pytest.skip("The MiniMax block kernel runs on H100 only.")
    starts, ids = _router_tokens(seq, 4, 128, q.device)

    out = block_attention(q, k, v, ids, starts, 128**-0.5)
    references = reference_leaves(q, k, v)
    expected = indexed_attention_torch(*references, ids, None, 128**-0.5)
    assert_rows_close(out, expected, ROW_RTOL[torch.bfloat16])
    grad = torch.randn_like(out)
    for result, reference in zip(
        torch.autograd.grad(out, (q, k, v), grad), torch.autograd.grad(expected, references, grad.float()), strict=True
    ):
        assert_rows_close(result, reference, GRAD_RTOL[torch.bfloat16])
