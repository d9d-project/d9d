import pytest
import torch
from d9d_kernel.moe_permute import moe_permute, moe_unpermute
from torch.testing import assert_close

from d9d_kernel_dev.moe_permute.reference_impl import moe_permute_torch, moe_unpermute_torch


def _build_routing(
    num_tokens: int, num_experts: int, top_k: int, used_experts: list[int], drop: float, non_contiguous: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # Each token picks top_k distinct experts of used_experts. A dropped entry is -1, as DeepEP marks remote experts.
    used = torch.tensor(used_experts, device="cuda")
    topk_ids = used[torch.rand(num_tokens, len(used_experts), device="cuda").argsort(dim=1)[:, :top_k]]
    topk_ids[torch.rand(num_tokens, top_k, device="cuda") < drop] = -1
    topk_weights = torch.rand(num_tokens, top_k, device="cuda")
    if non_contiguous:
        topk_ids = topk_ids.T.contiguous().T
        topk_weights = torch.stack([topk_weights, torch.rand_like(topk_weights)], dim=-1)[..., 0]
    return topk_ids, topk_weights


@pytest.mark.local
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size", "num_experts", "top_k", "used_experts", "drop", "non_contiguous"),
    [
        pytest.param(300, 333, 8, 4, range(8), 0.0, False, id="dense"),
        pytest.param(300, 333, 8, 4, range(8), 0.3, False, id="dropped_entries"),
        pytest.param(300, 333, 8, 4, range(8), 1.0, False, id="all_dropped"),
        pytest.param(300, 2048, 16, 4, [1, 2, 3, 6, 7, 9, 10, 11, 12], 0.2, False, id="empty_experts"),
        pytest.param(0, 333, 8, 4, range(8), 0.0, False, id="no_tokens"),
        pytest.param(257, 4096, 32, 8, range(32), 0.3, True, id="non_contiguous"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_permute_unpermute(
    num_tokens, hidden_size, num_experts, top_k, used_experts, drop, non_contiguous, dtype
) -> None:
    topk_ids, topk_weights = _build_routing(num_tokens, num_experts, top_k, list(used_experts), drop, non_contiguous)
    x = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)
    if non_contiguous:
        x = torch.randn(hidden_size, num_tokens, device="cuda", dtype=dtype).T
    num_out_rows = int((topk_ids >= 0).sum())
    y = torch.randn(num_out_rows, hidden_size, device="cuda", dtype=dtype)
    grad_permuted_x = torch.randn(num_out_rows, hidden_size, device="cuda", dtype=dtype)
    grad_permuted_weights = torch.randn(num_out_rows, device="cuda")
    grad_out = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)

    x_k, weights_k, y_k = (t.detach().clone().requires_grad_() for t in (x, topk_weights, y))
    permuted_x, permuted_weights, tokens_per_expert, row_map = moe_permute(
        x_k, topk_ids, weights_k, num_experts, num_out_rows
    )
    out = moe_unpermute(y_k, row_map)
    torch.autograd.backward((permuted_x, permuted_weights, out), (grad_permuted_x, grad_permuted_weights, grad_out))

    # The reference sums in fp32, as the kernel does.
    x_ref, weights_ref, y_ref = (t.detach().float().requires_grad_() for t in (x, topk_weights, y))
    permuted_x_ref, permuted_weights_ref, tokens_per_expert_ref, row_map_ref = moe_permute_torch(
        x_ref, topk_ids, weights_ref, num_experts
    )
    out_ref = moe_unpermute_torch(y_ref, row_map_ref)
    torch.autograd.backward(
        (permuted_x_ref, permuted_weights_ref, out_ref),
        (grad_permuted_x.float(), grad_permuted_weights, grad_out.float()),
    )

    assert torch.equal(row_map, row_map_ref)
    assert torch.equal(tokens_per_expert, tokens_per_expert_ref)
    assert_close(permuted_x, permuted_x_ref.to(dtype))
    assert_close(permuted_weights, permuted_weights_ref)
    assert_close(out, out_ref.to(dtype))
    assert_close(x_k.grad, x_ref.grad.to(dtype))
    assert_close(weights_k.grad, weights_ref.grad)
    assert_close(y_k.grad, y_ref.grad.to(dtype))


@pytest.mark.local
def test_moe_unpermute_large_offsets() -> None:
    # 528000 rows of 4096 elements hold more than 2**31 elements, so 32-bit offsets of the last rows would overflow.
    num_tokens, top_k, hidden_size = 66000, 8, 4096
    row_map = torch.arange(num_tokens * top_k, device="cuda", dtype=torch.int32).view(num_tokens, top_k)
    y = torch.randn(num_tokens * top_k, hidden_size, device="cuda", dtype=torch.bfloat16)

    out = moe_unpermute(y, row_map)

    # The last tokens read the rows past 2**31 elements. A reference of all tokens needs too much memory.
    assert_close(out[-1000:], moe_unpermute_torch(y, row_map[-1000:]))
