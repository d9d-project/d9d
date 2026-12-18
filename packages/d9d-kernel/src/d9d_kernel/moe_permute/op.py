import torch
import triton
import triton.language as tl


def build_row_map(
    topk_ids: torch.Tensor, num_experts: int, num_out_rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes where each routed entry of the tokens goes in the permuted rows.

    The rows are grouped by expert, and the rows of one expert are ordered by token.

    Args:
        topk_ids: Local expert of each entry, or ``-1`` for an entry without a row. Shape: ``(num_tokens, top_k)``.
        num_experts: Number of local experts.
        num_out_rows: Number of entries of ``topk_ids`` that are not ``-1``.

    Returns:
        A tuple of:

        *   The entry of ``topk_ids``, flattened, that each row comes from. Shape: ``(num_out_rows,)``.
        *   The number of rows of each expert. Shape: ``(num_experts,)``.
        *   The row of each entry, or ``-1``. Shape: ``(num_tokens, top_k)``.
    """
    num_tokens, top_k = topk_ids.shape
    num_entries = num_tokens * top_k
    # A key holds the expert and the entry, so sorting it groups the rows by expert and keeps the token order within
    # an expert. The keys are unique, so the sort needs no stability.
    key_dtype = torch.int32 if (num_experts + 1) * num_entries <= torch.iinfo(torch.int32).max else torch.int64
    flat_ids = topk_ids.reshape(-1)
    # An entry without a row sorts after all experts.
    experts = torch.where(flat_ids >= 0, flat_ids, num_experts).to(key_dtype)
    keys = experts * num_entries + torch.arange(num_entries, device=topk_ids.device, dtype=key_dtype)
    sorted_keys, order = torch.sort(keys)
    entry_of_row = order[:num_out_rows]

    expert_starts = torch.arange(num_experts + 1, device=topk_ids.device, dtype=key_dtype) * num_entries
    # torch.bincount() would copy the counts to the host.
    tokens_per_expert = torch.searchsorted(sorted_keys, expert_starts).diff()

    row_map = torch.full((num_entries,), -1, device=topk_ids.device, dtype=torch.int32)
    row_map.scatter_(0, entry_of_row, torch.arange(num_out_rows, device=topk_ids.device, dtype=torch.int32))
    return entry_of_row, tokens_per_expert, row_map.view(num_tokens, top_k)


_CONFIGS = [
    triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
    triton.Config({"BLOCK_SIZE": 4096}, num_warps=16),
]


@triton.autotune(configs=_CONFIGS, key=["hidden_size", "TOP_K"])
@triton.jit
def _moe_permute_kernel(
    x_ptr: tl.tensor,
    row_map_ptr: tl.tensor,
    out_ptr: tl.tensor,
    hidden_size: int,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program reads a block of one token once and writes it to every row of the token. A gather of the rows
    # would read the token once per row.
    token = tl.program_id(axis=0).to(tl.int64)
    cols = tl.program_id(axis=1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = cols < hidden_size

    values = tl.load(x_ptr + token * hidden_size + cols, mask=col_mask)
    for k in tl.static_range(TOP_K):
        # 64-bit offsets: the permuted rows can hold more than 2**31 elements.
        row = tl.load(row_map_ptr + token * TOP_K + k).to(tl.int64)
        tl.store(out_ptr + row * hidden_size + cols, values, mask=col_mask & (row >= 0))


def moe_permute_rows(x: torch.Tensor, row_map: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Copies each token to its permuted rows.

    Args:
        x: Tokens. Shape: ``(num_tokens, hidden_size)``.
        row_map: The row of each entry, or ``-1``. Every row from ``0`` to ``num_rows - 1`` must appear in it once.
            Shape: ``(num_tokens, top_k)``.
        num_rows: Number of permuted rows.

    Returns:
        The permuted rows. Shape: ``(num_rows, hidden_size)``.
    """
    x = x.contiguous()
    row_map = row_map.contiguous()
    num_tokens, top_k = row_map.shape
    hidden_size = x.shape[1]

    out = torch.empty((num_rows, hidden_size), device=x.device, dtype=x.dtype)
    # Triton cannot launch an empty grid.
    if num_tokens == 0 or hidden_size == 0:
        return out

    def _grid(meta: dict[str, int]) -> tuple[int, ...]:
        return num_tokens, triton.cdiv(hidden_size, meta["BLOCK_SIZE"])

    _moe_permute_kernel[_grid](x, row_map, out, hidden_size=hidden_size, TOP_K=top_k)
    return out


@triton.autotune(configs=_CONFIGS, key=["hidden_size", "TOP_K"])
@triton.jit
def _moe_unpermute_kernel(
    y_ptr: tl.tensor,
    row_map_ptr: tl.tensor,
    out_ptr: tl.tensor,
    hidden_size: int,
    TOP_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # One program sums a block of the rows of one token, so it needs no atomic adds.
    token = tl.program_id(axis=0).to(tl.int64)
    cols = tl.program_id(axis=1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col_mask = cols < hidden_size

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        # 64-bit offsets: the permuted rows can hold more than 2**31 elements.
        row = tl.load(row_map_ptr + token * TOP_K + k).to(tl.int64)
        values = tl.load(y_ptr + row * hidden_size + cols, mask=col_mask & (row >= 0), other=0.0)
        acc += values.to(tl.float32)

    tl.store(out_ptr + token * hidden_size + cols, acc.to(out_ptr.dtype.element_ty), mask=col_mask)


def moe_unpermute_rows(y: torch.Tensor, row_map: torch.Tensor) -> torch.Tensor:
    """Sums the permuted rows of each token in fp32.

    It is the adjoint of ``moe_permute_rows()``.

    Args:
        y: Permuted rows. Shape: ``(num_rows, hidden_size)``.
        row_map: The row of each entry, or ``-1``. Shape: ``(num_tokens, top_k)``.

    Returns:
        The sum of the rows of each token, in the dtype of ``y``. Shape: ``(num_tokens, hidden_size)``.
    """
    y = y.contiguous()
    row_map = row_map.contiguous()
    num_tokens, top_k = row_map.shape
    hidden_size = y.shape[1]

    out = torch.empty((num_tokens, hidden_size), device=y.device, dtype=y.dtype)
    # Triton cannot launch an empty grid.
    if num_tokens == 0 or hidden_size == 0:
        return out

    def _grid(meta: dict[str, int]) -> tuple[int, ...]:
        return num_tokens, triton.cdiv(hidden_size, meta["BLOCK_SIZE"])

    _moe_unpermute_kernel[_grid](y, row_map, out, hidden_size=hidden_size, TOP_K=top_k)
    return out
