from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@dataclass(frozen=True)
class _Tiling:
    """The tiles of the logits that the backward pass computes or skips as a whole.

    Attributes:
        tokens: Tokens per tile.
        vocab: Vocabulary entries per tile.
    """

    tokens: int
    vocab: int


# Exact gradients need every tile, and large tiles run the matmuls fastest. Skipping needs small tiles: on the
# hidden states of Qwen3-1.7B, 0.04% of the softmax probabilities exceed 2^-12, but 44% of the 128 x 128 tiles
# and 13% of the 32 x 32 tiles hold one.
_EXACT_TILING = _Tiling(tokens=128, vocab=128)
_SKIP_TILING = _Tiling(tokens=32, vocab=32)

# The steps along the summed dimension of the gradient matmuls. Both tilings hold whole steps.
_MATMUL_BLOCK_K = 32

# The block of the forward matmul. It holds whole tiles of both tilings.
_FORWARD_BLOCK_TOKENS = 128
_FORWARD_BLOCK_VOCAB = 128

# Vocabulary blocks or tiles that the merge kernel reads at once.
_MERGE_WIDTH = 16


def _tiling(skip_tiles: bool) -> _Tiling:
    return _SKIP_TILING if skip_tiles else _EXACT_TILING


def _dot_precision(dtype: torch.dtype) -> str:
    # For fp32 inputs, tl.dot() defaults to TF32. Use full precision, so that fp32 inputs give fp32 results.
    return "ieee" if dtype == torch.float32 else "tf32"


def _matmul_launch_options(dtype: torch.dtype) -> dict[str, int]:
    # Four stages of fp32 tiles do not fit into the shared memory of Ampere GPUs.
    return {"num_warps": 4, "num_stages": 2 if dtype == torch.float32 else 4}


@triton.jit
def _tile_position(
    pid: tl.tensor, n_token_tiles: int, n_vocab_tiles: int, GROUP: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    # Neighboring programs share token tiles, so that the token rows stay in the L2 cache.
    width = GROUP * n_vocab_tiles
    group_id = pid // width
    first_token_tile = group_id * GROUP
    group_size = min(n_token_tiles - first_token_tile, GROUP)
    token_tile = first_token_tile + (pid % width) % group_size
    vocab_tile = (pid % width) // group_size
    return token_tile, vocab_tile


@triton.jit
def _logits_tile(
    hidden_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    offs_t: tl.tensor,
    offs_v: tl.tensor,
    n_tokens: int,
    n_vocab: int,
    hidden_size: int,
    stride_hidden: int,
    stride_weight: int,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
) -> tl.tensor:
    offs_d = tl.arange(0, BLOCK_D)
    acc = tl.zeros((BLOCK_T, BLOCK_V), dtype=tl.float32)
    for d in range(0, hidden_size, BLOCK_D):
        mask_d = (d + offs_d) < hidden_size
        h = tl.load(
            hidden_ptr + offs_t[:, None] * stride_hidden + (d + offs_d)[None, :],
            mask=(offs_t < n_tokens)[:, None] & mask_d[None, :],
            other=0.0,
        )
        w = tl.load(
            weight_ptr + offs_v[None, :] * stride_weight + (d + offs_d)[:, None],
            mask=(offs_v < n_vocab)[None, :] & mask_d[:, None],
            other=0.0,
        )
        acc = tl.dot(h, w, acc, input_precision=DOT_PRECISION)
    return acc


@triton.jit
def _forward_kernel(
    hidden_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    block_max_ptr: tl.tensor,
    block_sum_ptr: tl.tensor,
    tile_mass_ptr: tl.tensor,
    targets_ptr: tl.tensor,
    target_logit_ptr: tl.tensor,
    inv_temperature: float,
    n_tokens: int,
    n_vocab: int,
    hidden_size: int,
    n_token_blocks: int,
    n_vocab_blocks: int,
    n_vocab_tiles: int,
    stride_hidden: int,
    stride_weight: int,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_V: tl.constexpr,
    HAS_TILE_MASS: tl.constexpr,
    GROUP: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    token_block, vocab_block = _tile_position(tl.program_id(0), n_token_blocks, n_vocab_blocks, GROUP)
    offs_t = token_block.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_v = vocab_block.to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_t = offs_t < n_tokens

    logits = _logits_tile(
        hidden_ptr,
        weight_ptr,
        offs_t,
        offs_v,
        n_tokens,
        n_vocab,
        hidden_size,
        stride_hidden,
        stride_weight,
        BLOCK_T,
        BLOCK_V,
        BLOCK_D,
        DOT_PRECISION,
    )
    logits = tl.where((offs_v < n_vocab)[None, :], logits * inv_temperature, float("-inf"))

    # Each target lies in one vocabulary block, so one program writes its logit, from the same fp32 tile as the
    # log-sum-exp. Ignored tokens match no column and keep no logit.
    targets = tl.load(targets_ptr + offs_t, mask=mask_t, other=-1)
    is_target = offs_v[None, :] == targets[:, None]
    target_logit = tl.sum(tl.where(is_target, logits, 0.0), axis=1)
    tl.store(target_logit_ptr + offs_t, target_logit, mask=mask_t & (tl.max(is_target.to(tl.int32), axis=1) > 0))

    # Every block holds at least one vocabulary entry, so the maximum is finite.
    row_max = tl.max(logits, axis=1)
    weights = tl.exp(logits - row_max[:, None])
    row_sum = tl.sum(weights, axis=1)
    block_offs = vocab_block.to(tl.int64) * n_tokens + offs_t
    tl.store(block_max_ptr + block_offs, row_max, mask=mask_t)
    tl.store(block_sum_ptr + block_offs, row_sum, mask=mask_t)

    if HAS_TILE_MASS:
        # The mass of a tile relative to the block maximum, in (0, TILE_V]. It only decides which tiles to skip, so
        # bf16 is precise enough, and it halves the memory. Rounding to nearest can lower a value by 2^-8, so the
        # margin of 2^-7 keeps the stored value an upper bound.
        tile_mass = tl.sum(tl.reshape(weights, (BLOCK_T, BLOCK_V // TILE_V, TILE_V)), axis=2) * 1.0078125
        vocab_tile = vocab_block * (BLOCK_V // TILE_V) + tl.arange(0, BLOCK_V // TILE_V)
        tl.store(
            tile_mass_ptr + vocab_tile.to(tl.int64)[None, :] * n_tokens + offs_t[:, None],
            tile_mass.to(tile_mass_ptr.dtype.element_ty),
            mask=mask_t[:, None] & (vocab_tile < n_vocab_tiles)[None, :],
        )


@triton.jit
def _merge_kernel(
    block_max_ptr: tl.tensor,
    block_sum_ptr: tl.tensor,
    tile_mass_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    token_tile_mass_ptr: tl.tensor,
    n_tokens: int,
    n_vocab_blocks: int,
    n_vocab_tiles: int,
    TILE_T: tl.constexpr,
    TILES_PER_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_TILE_MASS: tl.constexpr,
):
    token_tile = tl.program_id(0)
    offs_t = token_tile.to(tl.int64) * TILE_T + tl.arange(0, TILE_T)
    mask_t = offs_t < n_tokens
    offs_w = tl.arange(0, WIDTH)

    # The blocks merge in a fixed order, so the result does not depend on the scheduling of the programs.
    run_max = tl.full((TILE_T,), float("-inf"), dtype=tl.float32)
    run_sum = tl.zeros((TILE_T,), dtype=tl.float32)
    for v in range(0, n_vocab_blocks, WIDTH):
        mask = ((v + offs_w) < n_vocab_blocks)[:, None] & mask_t[None, :]
        offs = (v + offs_w).to(tl.int64)[:, None] * n_tokens + offs_t[None, :]
        block_max = tl.load(block_max_ptr + offs, mask=mask, other=float("-inf"))
        block_sum = tl.load(block_sum_ptr + offs, mask=mask, other=0.0)
        new_max = tl.maximum(run_max, tl.max(block_max, axis=0))
        # Rows past n_tokens have no finite maximum. Keep them finite, so that they do not produce NaN.
        new_max = tl.where(mask_t, new_max, 0.0)
        run_sum = run_sum * tl.exp(run_max - new_max) + tl.sum(block_sum * tl.exp(block_max - new_max[None, :]), axis=0)
        run_max = new_max

    lse = run_max + tl.log(run_sum)
    tl.store(lse_ptr + offs_t, lse, mask=mask_t)

    if HAS_TILE_MASS:
        # The softmax mass of each row in a tile, with the largest over the rows of the token tile.
        for v in range(0, n_vocab_tiles, WIDTH):
            mask = ((v + offs_w) < n_vocab_tiles)[:, None] & mask_t[None, :]
            offs = (v + offs_w).to(tl.int64)[:, None] * n_tokens + offs_t[None, :]
            block_offs = ((v + offs_w) // TILES_PER_BLOCK).to(tl.int64)[:, None] * n_tokens + offs_t[None, :]
            tile_mass = tl.load(tile_mass_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            block_max = tl.load(block_max_ptr + block_offs, mask=mask, other=0.0)
            mass = tl.max(tl.where(mask, tile_mass * tl.exp(block_max - lse[None, :]), 0.0), axis=1)
            tl.store(
                token_tile_mass_ptr + token_tile.to(tl.int64) * n_vocab_tiles + v + offs_w,
                mass,
                mask=(v + offs_w) < n_vocab_tiles,
            )


@triton.jit
def _grad_logits_kernel(
    hidden_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    grad_loss_ptr: tl.tensor,
    targets_ptr: tl.tensor,
    keep_ptr: tl.tensor,
    grad_logits_ptr: tl.tensor,
    inv_temperature: float,
    n_tokens: int,
    n_vocab_chunk: int,
    hidden_size: int,
    vocab_start: int,
    n_token_tiles: int,
    n_vocab_tiles: int,
    stride_hidden: int,
    stride_weight: int,
    stride_grad_logits: int,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_D: tl.constexpr,
    GROUP: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    token_tile, vocab_tile = _tile_position(tl.program_id(0), n_token_tiles, n_vocab_tiles, GROUP)
    # Skipped tiles stay unwritten. The matmul kernels read only the kept tiles.
    if tl.load(keep_ptr + token_tile * n_vocab_tiles + vocab_tile) == 0:
        return

    offs_t = token_tile.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_v = vocab_tile.to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    logits = _logits_tile(
        hidden_ptr,
        weight_ptr,
        offs_t,
        offs_v,
        n_tokens,
        n_vocab_chunk,
        hidden_size,
        stride_hidden,
        stride_weight,
        BLOCK_T,
        BLOCK_V,
        BLOCK_D,
        DOT_PRECISION,
    )

    lse = tl.load(lse_ptr + offs_t, mask=offs_t < n_tokens, other=0.0)
    grad_loss = tl.load(grad_loss_ptr + offs_t, mask=offs_t < n_tokens, other=0.0)
    target = tl.load(targets_ptr + offs_t, mask=offs_t < n_tokens, other=-1) - vocab_start
    # Subtract the target before the rounding: for a confident token, softmax and target cancel, and their
    # difference is far below the rounding error of each of them. expm1() computes p - 1 without the cancellation.
    is_target = offs_v[None, :] == target[:, None]
    shifted = logits * inv_temperature - lse[:, None]
    # The gradient of the logits before the division by the temperature gets the factor 1 / temperature.
    scale = grad_loss * inv_temperature
    grad_logits = tl.where(is_target, libdevice.expm1(shifted), tl.exp(shifted)) * scale[:, None]
    tl.store(
        grad_logits_ptr + offs_t[:, None] * stride_grad_logits + offs_v[None, :],
        grad_logits.to(grad_logits_ptr.dtype.element_ty),
        mask=(offs_t < n_tokens)[:, None] & (offs_v < n_vocab_chunk)[None, :],
    )


@triton.jit
def _grad_hidden_kernel(
    grad_logits_ptr: tl.tensor,
    weight_ptr: tl.tensor,
    tile_index_ptr: tl.tensor,
    tile_count_ptr: tl.tensor,
    grad_hidden_ptr: tl.tensor,
    n_tokens: int,
    n_vocab_chunk: int,
    hidden_size: int,
    n_vocab_tiles: int,
    stride_grad_logits: int,
    stride_weight: int,
    stride_grad_hidden: int,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    token_tile = tl.program_id(0)
    offs_t = token_tile.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, BLOCK_K)

    # Sum over the kept vocabulary tiles of this token tile, in ascending order.
    steps = BLOCK_V // BLOCK_K
    n_steps = tl.load(tile_count_ptr + token_tile) * steps
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for step in range(0, n_steps):
        vocab_tile = tl.load(tile_index_ptr + token_tile * n_vocab_tiles + step // steps)
        offs_v = vocab_tile.to(tl.int64) * BLOCK_V + (step % steps) * BLOCK_K + offs_k
        mask_v = offs_v < n_vocab_chunk
        grad_logits = tl.load(
            grad_logits_ptr + offs_t[:, None] * stride_grad_logits + offs_v[None, :],
            mask=(offs_t < n_tokens)[:, None] & mask_v[None, :],
            other=0.0,
        )
        w = tl.load(
            weight_ptr + offs_v[:, None] * stride_weight + offs_d[None, :],
            mask=mask_v[:, None] & (offs_d < hidden_size)[None, :],
            other=0.0,
        )
        acc = tl.dot(grad_logits, w, acc, input_precision=DOT_PRECISION)

    # The fp32 accumulator sums the vocabulary chunks.
    mask = (offs_t < n_tokens)[:, None] & (offs_d < hidden_size)[None, :]
    ptrs = grad_hidden_ptr + offs_t[:, None] * stride_grad_hidden + offs_d[None, :]
    tl.store(ptrs, acc + tl.load(ptrs, mask=mask, other=0.0), mask=mask)


@triton.jit
def _grad_weight_kernel(
    grad_logits_ptr: tl.tensor,
    hidden_ptr: tl.tensor,
    tile_index_ptr: tl.tensor,
    tile_count_ptr: tl.tensor,
    grad_weight_ptr: tl.tensor,
    n_tokens: int,
    n_vocab_chunk: int,
    hidden_size: int,
    n_token_tiles: int,
    stride_grad_logits: int,
    stride_hidden: int,
    stride_grad_weight: int,
    BLOCK_T: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    vocab_tile = tl.program_id(0)
    offs_v = vocab_tile.to(tl.int64) * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, BLOCK_K)

    # Sum over the kept token tiles of this vocabulary tile, in ascending order.
    steps = BLOCK_T // BLOCK_K
    n_steps = tl.load(tile_count_ptr + vocab_tile) * steps
    acc = tl.zeros((BLOCK_V, BLOCK_D), dtype=tl.float32)
    for step in range(0, n_steps):
        token_tile = tl.load(tile_index_ptr + vocab_tile * n_token_tiles + step // steps)
        offs_t = token_tile.to(tl.int64) * BLOCK_T + (step % steps) * BLOCK_K + offs_k
        mask_t = offs_t < n_tokens
        grad_logits = tl.load(
            grad_logits_ptr + offs_t[None, :] * stride_grad_logits + offs_v[:, None],
            mask=mask_t[None, :] & (offs_v < n_vocab_chunk)[:, None],
            other=0.0,
        )
        h = tl.load(
            hidden_ptr + offs_t[:, None] * stride_hidden + offs_d[None, :],
            mask=mask_t[:, None] & (offs_d < hidden_size)[None, :],
            other=0.0,
        )
        acc = tl.dot(grad_logits, h, acc, input_precision=DOT_PRECISION)

    # Vocabulary tiles without kept token tiles get zeros.
    tl.store(
        grad_weight_ptr + offs_v[:, None] * stride_grad_weight + offs_d[None, :],
        acc.to(grad_weight_ptr.dtype.element_ty),
        mask=(offs_v < n_vocab_chunk)[:, None] & (offs_d < hidden_size)[None, :],
    )


def linear_cross_entropy_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    temperature: float,
    compute_tile_mass: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Computes the cross-entropy of ``hidden_states @ weight.T / temperature`` without materializing the logits.

    Args:
        hidden_states: Hidden states with a contiguous last dimension. Shape: ``(n_tokens, hidden_size)``.
        weight: Output projection with a contiguous last dimension and the dtype of ``hidden_states``.
            Shape: ``(vocab_size, hidden_size)``.
        targets: Target vocabulary indices. Shape: ``(n_tokens,)``.
        ignore_index: Target value of the tokens that get zero loss.
        temperature: The value that divides the logits.
        compute_tile_mass: Whether to return the tile masses, which the backward pass needs to skip tiles.

    Returns:
        A tuple of the loss in fp32, the log-sum-exp in fp32 and the tile masses or ``None``. The mass of a tile
        bounds the softmax mass that each of its tokens has in it. Shapes: ``(n_tokens,)``, ``(n_tokens,)`` and
        ``(n_token_tiles, n_vocab_tiles)``.
    """
    n_tokens, hidden_size = hidden_states.shape
    n_vocab = weight.shape[0]
    device = hidden_states.device
    tiling = _tiling(compute_tile_mass)
    n_token_blocks = triton.cdiv(n_tokens, _FORWARD_BLOCK_TOKENS)
    n_vocab_blocks = triton.cdiv(n_vocab, _FORWARD_BLOCK_VOCAB)
    n_token_tiles = triton.cdiv(n_tokens, tiling.tokens)
    n_vocab_tiles = triton.cdiv(n_vocab, tiling.vocab)

    block_max = torch.empty((n_vocab_blocks, n_tokens), device=device, dtype=torch.float32)
    block_sum = torch.empty_like(block_max)
    tile_mass = (
        torch.empty((n_vocab_tiles, n_tokens), device=device, dtype=torch.bfloat16) if compute_tile_mass else None
    )
    target_logit = torch.empty((n_tokens,), device=device, dtype=torch.float32)
    grid = (n_token_blocks * n_vocab_blocks,)
    _forward_kernel[grid](
        hidden_states,
        weight,
        block_max,
        block_sum,
        tile_mass,
        targets,
        target_logit,
        1.0 / temperature,
        n_tokens,
        n_vocab,
        hidden_size,
        n_token_blocks,
        n_vocab_blocks,
        n_vocab_tiles,
        hidden_states.stride(0),
        weight.stride(0),
        BLOCK_T=_FORWARD_BLOCK_TOKENS,
        BLOCK_V=_FORWARD_BLOCK_VOCAB,
        BLOCK_D=32,
        TILE_V=tiling.vocab,
        HAS_TILE_MASS=compute_tile_mass,
        GROUP=8,
        DOT_PRECISION=_dot_precision(hidden_states.dtype),
        **_matmul_launch_options(hidden_states.dtype),
    )

    ignored = targets == ignore_index
    in_vocab = (targets >= 0) & (targets < n_vocab)

    lse = torch.empty((n_tokens,), device=device, dtype=torch.float32)
    token_tile_mass = (
        torch.empty((n_token_tiles, n_vocab_tiles), device=device, dtype=torch.float32) if compute_tile_mass else None
    )
    grid = (n_token_tiles,)
    _merge_kernel[grid](
        block_max,
        block_sum,
        tile_mass,
        lse,
        token_tile_mass,
        n_tokens,
        n_vocab_blocks,
        n_vocab_tiles,
        TILE_T=tiling.tokens,
        TILES_PER_BLOCK=_FORWARD_BLOCK_VOCAB // tiling.vocab,
        WIDTH=_MERGE_WIDTH,
        HAS_TILE_MASS=compute_tile_mass,
    )
    # A target outside the vocabulary matches no column, or a padding column past the vocabulary, so its logit is
    # not set. Its loss is NaN, so that the error shows.
    loss = torch.where(ignored, 0.0, torch.where(in_vocab, lse - target_logit, float("nan")))
    return loss, lse, token_tile_mass


def _kept_tile_lists(keep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Per row of the mask: the column indices of the kept tiles in ascending order, then the skipped ones.
    count = keep.sum(dim=1, dtype=torch.int32)
    index = torch.sort(keep, dim=1, descending=True, stable=True).indices.to(torch.int32).contiguous()
    return index, count


def linear_cross_entropy_backward(
    grad_loss: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int,
    loss: torch.Tensor | None,
    lse: torch.Tensor,
    tile_mass: torch.Tensor | None,
    temperature: float,
    grad_threshold: float,
    max_buffer_bytes: int,
    compute_grad_hidden: bool,
    compute_grad_weight: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Computes the gradients of ``linear_cross_entropy_forward()``.

    The pass recomputes the logits in chunks of the vocabulary. With ``tile_mass``, it skips the tiles of the logits
    with the smallest softmax mass. For each token, the L1 norm of the skipped softmax gradient stays below
    ``grad_threshold`` times the largest ``grad_loss.abs() * (1 - p_target)`` over the tokens. The tiles of the
    targets are never skipped. Without ``tile_mass``, it skips only the tiles of tokens with a zero gradient, and the
    gradients are exact.

    Args:
        grad_loss: Gradient of the loss. Shape: ``(n_tokens,)``.
        hidden_states: Hidden states of the forward pass. Shape: ``(n_tokens, hidden_size)``.
        weight: Output projection of the forward pass. Shape: ``(vocab_size, hidden_size)``.
        targets: Targets of the forward pass. Shape: ``(n_tokens,)``.
        ignore_index: Target value of the tokens that get zero loss.
        loss: Loss from ``linear_cross_entropy_forward()``, needed only with ``tile_mass``. Shape: ``(n_tokens,)``.
        lse: Log-sum-exp from ``linear_cross_entropy_forward()``. Shape: ``(n_tokens,)``.
        tile_mass: Tile masses from ``linear_cross_entropy_forward()``, or ``None`` for exact gradients.
        temperature: The temperature of the forward pass.
        grad_threshold: The share of the largest gradient mass that each token may lose. Used with ``tile_mass``.
        max_buffer_bytes: Upper bound of the buffer for the logit gradients of one vocabulary chunk. The chunk
            holds at least one tile.
        compute_grad_hidden: Whether to compute the gradient of ``hidden_states``.
        compute_grad_weight: Whether to compute the gradient of ``weight``.

    Returns:
        The gradients of ``hidden_states`` and ``weight``, or ``None`` for the ones not requested.

    Raises:
        ValueError: If ``tile_mass`` is given without ``loss``.
    """
    n_tokens, hidden_size = hidden_states.shape
    n_vocab = weight.shape[0]
    device = hidden_states.device
    dtype = hidden_states.dtype
    if n_tokens == 0:
        return (
            torch.zeros_like(hidden_states) if compute_grad_hidden else None,
            torch.zeros_like(weight) if compute_grad_weight else None,
        )
    if not compute_grad_hidden and not compute_grad_weight:
        return None, None
    # The fp32 accumulator sums the chunks. The weight gradient gets every row written once.
    grad_hidden = torch.zeros_like(hidden_states, dtype=torch.float32) if compute_grad_hidden else None
    grad_weight = torch.empty_like(weight) if compute_grad_weight else None

    dot_precision = _dot_precision(dtype)
    launch_options = _matmul_launch_options(dtype)
    tiling = _tiling(tile_mass is not None)
    n_token_tiles = triton.cdiv(n_tokens, tiling.tokens)
    n_vocab_tiles = triton.cdiv(n_vocab, tiling.vocab)

    # Ignored tokens and targets outside the vocabulary get no gradient.
    valid = (targets != ignore_index) & (targets >= 0) & (targets < n_vocab)
    grad_loss = torch.where(valid, grad_loss.float(), 0.0).contiguous()
    grad_tile = torch.nn.functional.pad(grad_loss.abs(), (0, n_token_tiles * tiling.tokens - n_tokens))
    grad_tile = grad_tile.view(n_token_tiles, tiling.tokens).amax(dim=1, keepdim=True)
    keep = (grad_tile > 0).expand(n_token_tiles, n_vocab_tiles)
    if tile_mass is not None:
        if loss is None:
            raise ValueError("Pass the loss together with tile_mass: the budget of the skipping needs it.")
        # The gradient of a token has the mass 2 * |grad_loss| * (1 - p_target). Each token may lose grad_threshold
        # times the largest of these masses in the call, so a token with a small gradient can lose a large share of
        # it. A budget relative to each token would let one confident token stop the skipping of its whole tile.
        # expm1() keeps 1 - p_target = 1 - exp(-loss) precise.
        budget = grad_threshold * (grad_loss.abs() * -torch.expm1(-loss)).max() / grad_tile.clamp(min=1e-30)
        # Skip the lightest tiles of each token tile while their total mass stays within the budget. The masses
        # bound the mass of every token, so the skipped softmax gradient of each token stays within the budget.
        sorted_mass, order = torch.sort(tile_mass, dim=1, stable=True)
        skip = torch.zeros_like(keep).scatter(1, order, torch.cumsum(sorted_mass, dim=1) <= budget)
        keep = keep & ~skip
    # Keep the tile of each target: its gradient is p - 1, which is large unless the token is confident, and then
    # it must cancel in fp32 in the tile. Ignored tokens mark an extra slot past the mask.
    target_tile = torch.arange(n_tokens, device=device) // tiling.tokens * n_vocab_tiles + targets // tiling.vocab
    target_tile = torch.where(valid & (grad_loss != 0), target_tile, n_token_tiles * n_vocab_tiles)
    keep = torch.cat([keep.flatten(), keep.new_zeros(1)]).to(torch.int8)
    keep[target_tile] = 1
    keep = keep[:-1].view(n_token_tiles, n_vocab_tiles)

    element_bytes = torch.finfo(dtype).bits // 8
    chunk_tiles = max(1, max_buffer_bytes // (n_tokens * tiling.vocab * element_bytes))
    chunk_size = min(chunk_tiles, n_vocab_tiles) * tiling.vocab
    grad_logits = torch.empty((n_tokens, chunk_size), device=device, dtype=dtype)

    block_d = 128
    for vocab_start in range(0, n_vocab, chunk_size):
        n_vocab_chunk = min(chunk_size, n_vocab - vocab_start)
        first_tile = vocab_start // tiling.vocab
        n_chunk_tiles = triton.cdiv(n_vocab_chunk, tiling.vocab)
        keep_chunk = keep[:, first_tile : first_tile + n_chunk_tiles]
        # The views move the pointers on the host, in 64 bits.
        weight_chunk = weight[vocab_start : vocab_start + n_vocab_chunk]

        grid = (n_token_tiles * n_chunk_tiles,)
        _grad_logits_kernel[grid](
            hidden_states,
            weight_chunk,
            lse,
            grad_loss,
            targets,
            keep_chunk.contiguous(),
            grad_logits,
            1.0 / temperature,
            n_tokens,
            n_vocab_chunk,
            hidden_size,
            vocab_start,
            n_token_tiles,
            n_chunk_tiles,
            hidden_states.stride(0),
            weight.stride(0),
            grad_logits.stride(0),
            BLOCK_T=tiling.tokens,
            BLOCK_V=tiling.vocab,
            BLOCK_D=32,
            GROUP=8,
            DOT_PRECISION=dot_precision,
            **launch_options,
        )

        if grad_hidden is not None:
            index, count = _kept_tile_lists(keep_chunk)
            grid = (n_token_tiles, triton.cdiv(hidden_size, block_d))
            _grad_hidden_kernel[grid](
                grad_logits,
                weight_chunk,
                index,
                count,
                grad_hidden,
                n_tokens,
                n_vocab_chunk,
                hidden_size,
                n_chunk_tiles,
                grad_logits.stride(0),
                weight.stride(0),
                grad_hidden.stride(0),
                BLOCK_T=tiling.tokens,
                BLOCK_V=tiling.vocab,
                BLOCK_K=_MATMUL_BLOCK_K,
                BLOCK_D=block_d,
                DOT_PRECISION=dot_precision,
                **launch_options,
            )

        if grad_weight is not None:
            index, count = _kept_tile_lists(keep_chunk.T)
            grid = (n_chunk_tiles, triton.cdiv(hidden_size, block_d))
            _grad_weight_kernel[grid](
                grad_logits,
                hidden_states,
                index,
                count,
                grad_weight[vocab_start : vocab_start + n_vocab_chunk],
                n_tokens,
                n_vocab_chunk,
                hidden_size,
                n_token_tiles,
                grad_logits.stride(0),
                hidden_states.stride(0),
                grad_weight.stride(0),
                BLOCK_T=tiling.tokens,
                BLOCK_V=tiling.vocab,
                BLOCK_K=_MATMUL_BLOCK_K,
                BLOCK_D=block_d,
                DOT_PRECISION=dot_precision,
                **launch_options,
            )

    return (grad_hidden.to(dtype) if grad_hidden is not None else None), grad_weight
