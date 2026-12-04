import dataclasses
from collections.abc import Sequence

import torch
from d9d.nn.attention.sdpa import AttentionWindow, SdpaKeyBlock, SdpaQueries, sdpa
from d9d.nn.attention.sdpa.backend import EagerSdpaBackendConfig, SdpaBackend, SdpaParameters, build_sdpa_backend
from d9d.pytree import TensorTree

from d9d_dev.nn.helper import sdpa_tolerance_for

DEVICE = "cuda"


@dataclasses.dataclass(frozen=True)
class SdpaCase:
    """The shapes and the mask of one attention computation over one key block."""

    lengths_q: tuple[int, ...]
    lengths_k: tuple[int, ...]
    window: AttentionWindow
    keys_behind: int = 0
    num_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 72
    v_head_dim: int = 40

    @property
    def cu_seqlens_q(self) -> torch.Tensor:
        return torch.tensor([0, *self.lengths_q], device=DEVICE).cumsum(0).to(torch.int32)

    @property
    def cu_seqlens_k(self) -> torch.Tensor:
        return torch.tensor([0, *self.lengths_k], device=DEVICE).cumsum(0).to(torch.int32)


# Every segment has as many queries as keys, causal.
CAUSAL = SdpaCase(lengths_q=(40, 24, 64), lengths_k=(40, 24, 64), window=AttentionWindow(None, 0))
# Fewer queries than keys, a segment without queries and a segment without keys.
RAGGED = SdpaCase(lengths_q=(5, 0, 9, 12), lengths_k=(7, 3, 9, 0), window=AttentionWindow(None, 0))
# More queries than keys, with the keys before the queries.
FEW_KEYS = SdpaCase(lengths_q=(8, 5), lengths_k=(2, 2), window=AttentionWindow(None, 0), keys_behind=6)

# Cases that a FlashAttention 2 kernel runs: -right <= keys_behind <= left.
FLASH2_CASES = [
    CAUSAL,
    RAGGED,
    dataclasses.replace(CAUSAL, window=AttentionWindow(None, None)),
    dataclasses.replace(CAUSAL, window=AttentionWindow(15, 0)),
    dataclasses.replace(RAGGED, window=AttentionWindow(8, 3)),
    dataclasses.replace(RAGGED, keys_behind=4),
    dataclasses.replace(RAGGED, window=AttentionWindow(10, 0), keys_behind=3),
]


@dataclasses.dataclass
class SdpaInputs:
    """The leaves of an attention computation and the gradients of its output and log-sum-exp."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    sink: torch.Tensor | None
    grad_out: torch.Tensor
    grad_lse: torch.Tensor

    def leaves(self) -> list[torch.Tensor]:
        return [t for t in (self.query, self.key, self.value, self.sink) if t is not None]


@dataclasses.dataclass
class SdpaResults:
    out: torch.Tensor
    lse: torch.Tensor
    grads: list[torch.Tensor]


def build_inputs(case: SdpaCase, dtype: torch.dtype, sink_shape: tuple[int, ...] | None = None) -> SdpaInputs:
    """Builds leaf tensors that require gradients, and the gradients of the results."""
    total_q, total_k = sum(case.lengths_q), sum(case.lengths_k)
    leaves = [
        torch.randn(total_q, case.num_heads, case.head_dim, device=DEVICE),
        torch.randn(total_k, case.num_kv_heads, case.head_dim, device=DEVICE),
        torch.randn(total_k, case.num_kv_heads, case.v_head_dim, device=DEVICE),
    ]
    if sink_shape is not None:
        leaves.append(torch.randn(sink_shape, device=DEVICE))
    leaves = [t.to(dtype).requires_grad_() for t in leaves]
    return SdpaInputs(
        *leaves[:3],
        sink=leaves[3] if sink_shape is not None else None,
        grad_out=torch.randn(total_q, case.num_heads, case.v_head_dim, device=DEVICE),
        grad_lse=torch.randn(case.num_heads, total_q, device=DEVICE),
    )


def to_float(inputs: SdpaInputs) -> SdpaInputs:
    """Copies the leaves to new ``torch.float32`` leaves."""
    leaves = [t.detach().float().requires_grad_() for t in inputs.leaves()]
    return dataclasses.replace(
        inputs, query=leaves[0], key=leaves[1], value=leaves[2], sink=leaves[3] if inputs.sink is not None else None
    )


def eager_backend(windows: tuple[AttentionWindow, ...], needs_lse_gradient: bool = False) -> SdpaBackend[None, None]:
    return build_sdpa_backend(
        SdpaParameters(windows=windows, needs_lse_gradient=needs_lse_gradient), EagerSdpaBackendConfig()
    )


def run_sdpa(
    backend: SdpaBackend,
    case: SdpaCase,
    inputs: SdpaInputs,
    read_lse: bool,
    windows: Sequence[AttentionWindow] | None = None,
    query_inputs: TensorTree | None = None,
    common_inputs: TensorTree | None = None,
    wrt: Sequence[torch.Tensor] | None = None,
) -> SdpaResults:
    """Runs ``sdpa()`` with one key block per window and backpropagates the gradients of ``inputs``."""
    queries = SdpaQueries(
        query=inputs.query,
        cu_seqlens_q=case.cu_seqlens_q,
        max_seqlen_q=max(case.lengths_q),
        scale=case.head_dim**-0.5,
        query_inputs=query_inputs,
        common_inputs=common_inputs,
    )
    blocks = [
        SdpaKeyBlock(
            key=inputs.key,
            value=inputs.value,
            cu_seqlens_k=case.cu_seqlens_k,
            max_seqlen_k=max(case.lengths_k),
            keys_behind=case.keys_behind,
            window=window,
        )
        for window in windows or (case.window,)
    ]
    result = sdpa(queries, blocks, backend, sink=inputs.sink)
    return _backpropagate(result.out, result.lse, inputs, read_lse, wrt)


def dense_attention(
    case: SdpaCase, inputs: SdpaInputs, read_lse: bool, wrt: Sequence[torch.Tensor] | None = None
) -> SdpaResults:
    """Computes attention over a full mask of all queries and keys with PyTorch autograd."""
    total_q, total_k = inputs.query.shape[0], inputs.key.shape[0]
    groups = case.num_heads // case.num_kv_heads

    def positions(cu_seqlens: torch.Tensor, total: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.arange(total, device=DEVICE)
        segment = torch.bucketize(tokens, cu_seqlens[1:], right=True)
        return segment, tokens - cu_seqlens[1:][segment] + 1

    segment_q, position_q = positions(case.cu_seqlens_q, total_q)
    segment_k, position_k = positions(case.cu_seqlens_k, total_k)
    distance = (position_q + case.keys_behind)[:, None] - position_k[None, :]
    visible = segment_q[:, None] == segment_k[None, :]
    left, right = case.window.left, case.window.right
    if left is not None:
        visible &= distance <= left
    if right is not None:
        visible &= distance >= -right

    key = inputs.key.float().repeat_interleave(groups, dim=1)
    value = inputs.value.float().repeat_interleave(groups, dim=1)
    scores = torch.einsum("qhd,khd->hqk", inputs.query.float(), key) * case.head_dim**-0.5
    scores = scores.masked_fill(~visible, float("-inf"))
    if inputs.sink is not None:
        scores = torch.cat([scores, inputs.sink.float().expand(case.num_heads, total_q)[..., None]], dim=-1)
        value = torch.cat([value, value.new_zeros(1, *value.shape[1:])])
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    out = torch.einsum("hqk,khd->qhd", probs, value)
    return _backpropagate(out, lse, inputs, read_lse, wrt)


def _backpropagate(
    out: torch.Tensor, lse: torch.Tensor, inputs: SdpaInputs, read_lse: bool, wrt: Sequence[torch.Tensor] | None
) -> SdpaResults:
    loss = (out.float() * inputs.grad_out).sum()
    if read_lse:
        # A query that sees nothing has lse = -inf. Leave it out of the loss.
        loss = loss + (torch.where(lse.isfinite(), lse, 0.0) * inputs.grad_lse).sum()
    grads = torch.autograd.grad(loss, wrt if wrt is not None else inputs.leaves())
    return SdpaResults(out=out.detach(), lse=lse.detach(), grads=list(grads))


def assert_results_close(actual: SdpaResults, expected: SdpaResults, dtype: torch.dtype) -> None:
    """Asserts that the results of a computation in ``dtype`` match a ``torch.float32`` reference."""
    tolerance = sdpa_tolerance_for(dtype)
    tensors = [(actual.out, expected.out), (actual.lse, expected.lse), *zip(actual.grads, expected.grads, strict=True)]
    for tensor, expected_tensor in tensors:
        torch.testing.assert_close(tensor.float(), expected_tensor.float(), atol=tolerance.atol, rtol=tolerance.rtol)


def assert_matches_eager(backend: SdpaBackend, case: SdpaCase, read_lse: bool) -> None:
    """Asserts that a backend in ``torch.bfloat16`` matches the eager backend in ``torch.float32``."""
    inputs = build_inputs(case, torch.bfloat16)
    actual = run_sdpa(backend, case, inputs, read_lse)
    expected = run_sdpa(eager_backend((case.window,), read_lse), case, to_float(inputs), read_lse)
    assert_results_close(actual, expected, torch.bfloat16)
