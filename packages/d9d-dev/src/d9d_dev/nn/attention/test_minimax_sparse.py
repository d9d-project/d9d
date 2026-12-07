import pytest
import torch
from d9d.nn.attention import MiniMaxSparseAttention, VarlenMetadata
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d_kernel.msa import select_blocks


@pytest.mark.local
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
@pytest.mark.parametrize("n", [7, 21])
def test_group_routing_and_training(device, n):
    torch.manual_seed(9)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    mod = MiniMaxSparseAttention(
        32, 4, 2, 16, RotaryEmbeddingStyle.HALF, index_head_dim=16, block_size=4, num_blocks=2
    ).to(device, dtype)
    x = torch.randn(1, n, 32, device=device, dtype=dtype, requires_grad=True)
    rope = (x.new_ones(1, n, 16), x.new_zeros(1, n, 16))
    packed = VarlenMetadata(torch.tensor([0, 5, n], device=device, dtype=torch.int32), max(5, n - 5))
    q, k, v = mod.attention.project_query_key_value(x, rope)
    iq = mod.index_q_proj(x.detach()).reshape(1, n, 2, 16)
    ik = mod.index_k_proj(x.detach())
    tol = 0.035 if device == "cuda" else 1e-5
    for warmup in (False, True):
        y, loss = mod(x, rope, packed, return_indexer_loss=True, indexer_warmup=warmup)
        output = []
        target_loss = x.new_zeros((), dtype=torch.float32)
        for t in range(n):
            start = 0 if t < 5 else 5
            local = (t - start) // 4
            groups = []
            for g in range(2):
                score = ik[0, start : t + 1].float() @ iq[0, t, g].float()
                best = int(score[: local * 4].reshape(-1, 4).amax(1).argmax()) if local else 0
                ids = (
                    list(range(t - start + 1))
                    if warmup
                    else [j for j in range(t - start + 1) if j // 4 in {local, best}]
                )
                main = q[0, t, g * 2 : g * 2 + 2].float() @ k[0, start : t + 1, g][ids].float().T * 16**-0.5
                prob = main.softmax(-1)
                target = prob.detach().mean(0)
                target_loss = target_loss + (target * (target.log() - (score[ids] * 16**-0.5).log_softmax(0))).sum()
                groups.append((prob @ v[0, start : t + 1, g][ids].float()).to(dtype))
            output.append(torch.cat(groups).flatten())
        ref = mod.attention.o_proj(torch.stack(output)[None])
        torch.testing.assert_close(y, ref, rtol=tol, atol=tol)
        torch.testing.assert_close(loss, target_loss / (2 * n), rtol=tol, atol=tol)
        params = (x, *mod.parameters())
        weight = torch.randn_like(y)
        got = torch.autograd.grad((y * weight).sum() + loss, params)
        want = torch.autograd.grad((ref * weight).sum() + target_loss / (2 * n), params, retain_graph=True)
        for a, b in zip(got, want, strict=True):
            torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.local
def test_current_and_historical_blocks():
    q = torch.ones(1, 7, 2, 1)
    q[:, :, 1] = -1
    k = torch.tensor([1, 4, -3, 0, 0, 0, 0], dtype=torch.float32).reshape(1, 7, 1)
    ids = select_blocks(q, k, 2, 2)
    assert ids[0, 6].tolist() == [[0, 3], [1, 3]]
    assert ids[0, 0].tolist() == [[-1, 0], [-1, 0]]


@pytest.mark.distributed
@pytest.mark.parametrize("with_loss", [True, False])
def test_sharded_gqa_with_different_document_counts(with_loss):
    import copy
    import os
    from itertools import pairwise

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    torch.manual_seed(28)
    ref = (
        MiniMaxSparseAttention(32, 4, 2, 16, RotaryEmbeddingStyle.HALF, index_head_dim=16, block_size=4, num_blocks=2)
        .cuda()
        .bfloat16()
    )
    layer = copy.deepcopy(ref)
    fully_shard(layer.index_q_proj, mesh=mesh)
    fully_shard(layer.index_k_proj, mesh=mesh)
    fully_shard(layer.attention, mesh=mesh, reshard_after_forward=True)
    fully_shard(layer, mesh=mesh, reshard_after_forward=True)
    x = torch.randn(1, 20, 32, device="cuda", dtype=torch.bfloat16)
    cuts = [0, 5, 5, 12, 20] if dist.get_rank() % 2 else [0, 20]
    packed = VarlenMetadata(
        torch.tensor(cuts, dtype=torch.int32, device=x.device), max(b - a for a, b in pairwise(cuts))
    )
    rope = (x.new_ones(1, 20, 16), x.new_zeros(1, 20, 16))
    for model in (ref, layer):
        if with_loss:
            y, kl = model(x, rope, packed, return_indexer_loss=True)
            loss = y.mean(dtype=torch.float32) + kl
        else:
            loss = model(x, rope, packed).mean(dtype=torch.float32)
        loss.backward()
    for baseline, sharded in zip(ref.parameters(), layer.parameters(), strict=True):
        if baseline.grad is None:
            assert sharded.grad is None
            continue
        grad = baseline.grad.float()
        dist.all_reduce(grad)
        torch.testing.assert_close(
            sharded.grad.full_tensor().float(), grad / dist.get_world_size(), rtol=0.02, atol=0.002
        )


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("dim", [160, 512])
def test_full_history_with_wide_heads(dim):
    x = torch.randn(1, 7, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rope = (x.new_ones(1, 7, 16), x.new_zeros(1, 7, 16))
    model = MiniMaxSparseAttention(
        32, 4, 2, dim, RotaryEmbeddingStyle.HALF, block_size=4, num_blocks=2, rope_dim=16
    ).to(x)
    packed = VarlenMetadata(torch.tensor([0, 3, 3, 7], device=x.device, dtype=torch.int32), 4)
    output = model(x, rope, packed)
    q, k, v = model.attention.project_query_key_value(x, rope)
    pos = torch.arange(7, device=x.device)
    segment = pos >= 3
    visible = (pos[:, None] >= pos) & (segment[:, None] == segment)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.repeat_interleave(2, 2).float()) * dim**-0.5
    probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    ref = model.attention.o_proj(
        torch.einsum("bhqk,bkhd->bqhd", probs, v.repeat_interleave(2, 2).float()).flatten(2).to(x.dtype)
    )
    torch.testing.assert_close(output, ref, rtol=0.03, atol=0.005)
    (grad,) = torch.autograd.grad(output.float().sum(), (x,))
    (expected,) = torch.autograd.grad(ref.float().sum(), (x,))
    torch.testing.assert_close(grad, expected, rtol=0.03, atol=0.012)


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_shared_block_gradients_match_dense_attention():
    from d9d.nn.attention import minimax_blocks
    from d9d.nn.attention.sdpa import AttentionWindow

    seq, block, heads = 523, 128, 4
    q, k, v = [
        torch.randn(1, seq, h, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for h in (heads, 1, 1)
    ]
    pos = torch.arange(seq, device=q.device, dtype=torch.int32)
    current = pos // block
    previous = torch.where(current > 0, (pos * 17) % current.clamp_min(1), -1)
    starts = torch.stack((previous, current), -1)[None, :, None] * block
    selection = minimax_blocks._RoutedMiniMaxBlocks(starts, block)
    actual = selection.attend(q, k, v, 128**-0.5, None, AttentionWindow(None, 0))

    selected = starts[0, :, 0, :, None]
    visible = ((selected >= 0) & (pos >= selected) & (pos < selected + block)).any(1) & (pos <= pos[:, None])
    scores = torch.einsum("bqhd,bkd->bhqk", q.float(), k[:, :, 0].float()) * 128**-0.5
    expected = torch.einsum("bhqk,bkd->bqhd", scores.masked_fill(~visible, -torch.inf).softmax(-1), v[:, :, 0].float())
    torch.testing.assert_close(actual.float(), expected, rtol=0.01, atol=0.005)
    grad = torch.randn_like(actual)
    result = torch.autograd.grad(actual, (q, k, v), grad)
    reference = torch.autograd.grad(expected, (q, k, v), grad.float())
    for got, want in zip(result, reference, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=0.03, atol=0.025)


@pytest.mark.local
@pytest.mark.parametrize("bad_batch", [True, False])
def test_minimax_block_metadata(bad_batch):
    from d9d.nn.attention.minimax_blocks import MiniMaxBlocks
    from d9d.nn.attention.sdpa import AttentionWindow

    q = torch.zeros(1, 259, 4, 128)
    k = q[:, :, :1]
    starts = torch.zeros(2 if bad_batch else 1, 259, 1, 1, dtype=torch.int32 if bad_batch else torch.float32)
    with pytest.raises(ValueError, match="MiniMax block indices"):
        MiniMaxBlocks(starts, 128).attend(q, k, k, 128**-0.5, None, AttentionWindow(None, 0))


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
def test_explicit_partial_blocks_match_selected_tokens():
    from d9d.nn.attention.minimax_blocks import MiniMaxBlocks
    from d9d.nn.attention.sdpa import AttentionWindow

    torch.manual_seed(21)
    n = 259
    q, k, v = (
        torch.randn(1, n, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True) for heads in (4, 1, 1)
    )
    start = torch.arange(n, device=q.device, dtype=torch.int32) // 128 * 128
    selection = MiniMaxBlocks(torch.stack((start, (start - 32).clamp_min(0)), -1)[None, :, None], 128)
    out = selection.attend(q, k, v, 128**-0.5, None, AttentionWindow(None, 0))[0, -1]
    indices = selection.tokens(0, n - 1, n).flatten()
    indices = indices[indices >= 0].long()
    logits = q[0, -1].float() @ k[0, indices, 0].float().T * 128**-0.5
    expected = logits.softmax(-1) @ v[0, indices, 0].float()
    torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.006)
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (q, k, v), grad)
    want = torch.autograd.grad(expected, (q, k, v), grad.float())
    for actual, ref in zip(got, want, strict=True):
        torch.testing.assert_close(actual.float(), ref.float(), rtol=0.025, atol=0.012)


@pytest.mark.local
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper block indexer"
)
def test_block_index_scores_matches_masked_dots():
    from d9d_kernel.msa.scores import block_index_scores

    torch.manual_seed(29)
    rows, block = 35, 128
    q = torch.randn(1, rows, 2, block, device="cuda", dtype=torch.bfloat16)[:, :, 1:].requires_grad_()
    k = torch.randn(1, block, 4 * block, device="cuda", dtype=torch.bfloat16).transpose(1, 2).float().requires_grad_()
    # Include duplicate blocks, padding, a partially visible current block and strided dScores.
    pos = torch.arange(rows, device=q.device)
    starts = torch.stack((torch.where(pos % 3 == 0, -block, 0), (pos % 2) * block, torch.full_like(pos, 2 * block)), -1)
    ids = starts[:, :, None] + torch.arange(block, device=q.device)
    ids = ids.masked_fill((starts[:, :, None] < 0) | (ids > (2 * block + pos[:, None, None])), -1).flatten(1)[None]
    actual = block_index_scores(q, k, ids, block)
    gathered = k[0, ids[0].clamp_min(0)].masked_fill(ids[0, :, :, None] < 0, 0)
    expected = (q[:, :, 0, None].float() * gathered).sum(-1)
    grad = torch.randn(actual.transpose(1, 2).shape, device=q.device).transpose(1, 2)
    assert not grad.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    for got, want in zip(
        torch.autograd.grad(actual, (q, k), grad), torch.autograd.grad(expected, (q, k), grad), strict=True
    ):
        torch.testing.assert_close(got, want, rtol=8e-3, atol=2e-3)


@pytest.mark.local
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper block indexer"
)
def test_block_index_scores_rounds_query_gradient_once():
    from d9d_kernel.msa.scores import block_index_scores

    q = torch.zeros(1, 16, 1, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.ones(1, 256, 128, device=q.device)
    ids = torch.arange(256, device=q.device).expand(1, 16, -1)
    out = block_index_scores(q, k, ids, 128)
    grad = torch.zeros_like(out)
    grad[..., 0], grad[..., 1], grad[..., 128] = 1.0, 1 / 256, -1.0
    (dq,) = torch.autograd.grad(out, q, grad)
    torch.testing.assert_close(dq, torch.full_like(q, 1 / 256), rtol=0, atol=0)
