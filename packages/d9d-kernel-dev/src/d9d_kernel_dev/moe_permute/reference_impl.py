import torch


def moe_permute_torch(
    x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # nonzero() lists the matches ordered by expert, then token, then k: the order of the permuted rows.
    experts = torch.arange(num_experts, device=topk_ids.device)
    expert_ids, token_ids, k_ids = (topk_ids[None] == experts[:, None, None]).nonzero(as_tuple=True)
    tokens_per_expert = torch.bincount(expert_ids, minlength=num_experts)
    row_map = torch.full(topk_ids.shape, -1, device=topk_ids.device, dtype=torch.int32)
    row_map[token_ids, k_ids] = torch.arange(len(token_ids), device=topk_ids.device, dtype=torch.int32)
    return x[token_ids], topk_weights[token_ids, k_ids], tokens_per_expert, row_map


def moe_unpermute_torch(y: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor:
    token_ids, k_ids = (row_map >= 0).nonzero(as_tuple=True)
    rows = y[row_map[token_ids, k_ids].long()].float()
    out = torch.zeros((row_map.shape[0], y.shape[1]), device=y.device, dtype=torch.float32)
    return out.index_add(0, token_ids, rows).to(y.dtype)
