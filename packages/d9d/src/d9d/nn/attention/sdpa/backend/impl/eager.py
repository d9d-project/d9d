import dataclasses
from typing import Any

import torch

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..config import EagerSdpaBackendConfig, SdpaParameters
from ..protocol import SdpaBackend
from .window import validate_window_size


@dataclasses.dataclass
class _Padding:
    """The tokens of a varlen tensor, padded to one row per segment.

    Attributes:
        index: The token of each slot, clamped to a valid token. Shape: ``(num_segments, max_seqlen)``.
        valid: Whether a slot holds a token of the segment. Shape: ``(num_segments, max_seqlen)``.
        position: The position of a slot, with the last token of the segment at 0.
            Shape: ``(num_segments, max_seqlen)``.
        segment: The segment of each token. Shape: ``(total,)``.
        offset: The slot of each token in its segment. Shape: ``(total,)``.
    """

    index: torch.Tensor
    valid: torch.Tensor
    position: torch.Tensor
    segment: torch.Tensor
    offset: torch.Tensor

    @classmethod
    def build(cls, cu_seqlens: torch.Tensor, max_seqlen: int, total: int) -> "_Padding":
        starts = cu_seqlens[:-1].long()
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        slots = torch.arange(max_seqlen, device=cu_seqlens.device)
        tokens = torch.arange(total, device=cu_seqlens.device)
        segment = torch.bucketize(tokens, cu_seqlens[1:].long(), right=True)
        return cls(
            index=(starts[:, None] + slots).clamp(max=max(total - 1, 0)),
            valid=slots < lengths[:, None],
            position=slots - lengths[:, None] + 1,
            segment=segment,
            offset=tokens - starts[segment],
        )

    def pad(self, tensor: torch.Tensor) -> torch.Tensor:
        # (total, ...) -> (num_segments, max_seqlen, ...) in torch.float32
        return tensor[self.index].float()

    def unpad(self, tensor: torch.Tensor) -> torch.Tensor:
        # (num_segments, max_seqlen, ...) -> (total, ...)
        return tensor[self.segment, self.offset]


@dataclasses.dataclass
class _Scores:
    """The scaled scores of the padded queries over the padded keys.

    Attributes:
        scores: The scores, ``-inf`` where a query does not see a key. Shape:
            ``(num_segments, num_heads, max_seqlen_q, max_seqlen_k)``.
        visible: Whether a query sees a key. Shape: ``(num_segments, 1, max_seqlen_q, max_seqlen_k)``.
        query: Shape: ``(num_segments, max_seqlen_q, num_heads, head_dim)``.
        key: Repeated to all query heads. Shape: ``(num_segments, max_seqlen_k, num_heads, head_dim)``.
        value: Repeated to all query heads. Shape: ``(num_segments, max_seqlen_k, num_heads, v_head_dim)``.
        q_padding: The padding of the queries.
        k_padding: The padding of the keys.
    """

    scores: torch.Tensor
    visible: torch.Tensor
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    q_padding: _Padding
    k_padding: _Padding


def _scores(queries: SdpaQueries[Any, Any], keys: SdpaKeyBlock) -> _Scores:
    num_heads = queries.query.shape[1]
    groups = num_heads // keys.key.shape[1]

    q_padding = _Padding.build(queries.cu_seqlens_q, queries.max_seqlen_q, queries.query.shape[0])
    k_padding = _Padding.build(keys.cu_seqlens_k, keys.max_seqlen_k, keys.key.shape[0])
    query = q_padding.pad(queries.query)
    key = k_padding.pad(keys.key).repeat_interleave(groups, dim=2)
    value = k_padding.pad(keys.value).repeat_interleave(groups, dim=2)

    # The distance from a query to a key. The last key of a segment is at 0, its last query at keys_behind.
    distance = (q_padding.position + keys.keys_behind)[:, :, None] - k_padding.position[:, None, :]
    visible = q_padding.valid[:, :, None] & k_padding.valid[:, None, :]
    left, right = keys.window_size
    if left is not None:
        visible = visible & (distance <= left)
    if right is not None:
        visible = visible & (distance >= -right)
    visible = visible[:, None]

    scores = torch.einsum("nqhd,nkhd->nhqk", query, key) * queries.scale
    scores = scores.masked_fill(~visible, float("-inf"))
    return _Scores(
        scores=scores,
        visible=visible,
        query=query,
        key=key,
        value=value,
        q_padding=q_padding,
        k_padding=k_padding,
    )


def _probabilities(scores: _Scores, lse: torch.Tensor) -> torch.Tensor:
    # A query that sees nothing has lse = -inf and zero probabilities, not exp(-inf + inf) = NaN.
    safe_lse = lse.masked_fill(lse == float("-inf"), 0.0)
    probs = torch.exp(scores.scores - safe_lse[..., None])
    return probs.masked_fill(~scores.visible, 0.0)


def _reduce_heads(tensor: torch.Tensor, num_kv_heads: int) -> torch.Tensor:
    # (num_segments, max_seqlen_k, num_heads, dim) -> (num_segments, max_seqlen_k, num_kv_heads, dim)
    n, k, h, d = tensor.shape
    return tensor.view(n, k, num_kv_heads, h // num_kv_heads, d).sum(dim=3)


class EagerSdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention implemented with explicit PyTorch ops.

    The backend serves every window and the gradient of the log-sum-exp, in any dtype on any device. It computes
    in ``torch.float32`` and pads the segments to the longest one, so it is a reference, not a fast path.
    """

    def __init__(self, config: EagerSdpaBackendConfig, params: SdpaParameters) -> None:
        """Constructs the ``EagerSdpa`` object.

        Args:
            config: Backend configuration.
            params: Structural layer parameters.

        Raises:
            ValueError: If a window of ``params`` is empty.
        """
        for window_size in params.window_sizes:
            validate_window_size(window_size)

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        validate_window_size(keys.window_size)

        scores = _scores(queries, keys)
        # (num_segments, num_heads, max_seqlen_q)
        lse = torch.logsumexp(scores.scores, dim=-1)
        out = torch.einsum("nhqk,nkhd->nqhd", _probabilities(scores, lse), scores.value)

        return SdpaOutput(
            out=scores.q_padding.unpad(out).to(keys.value.dtype),
            lse=scores.q_padding.unpad(lse.transpose(1, 2)).T.contiguous(),
        )

    def backward(
        self,
        queries: SdpaQueries[None, None],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[None, None]:
        validate_window_size(keys.window_size)

        scores = _scores(queries, keys)
        q_padding = scores.q_padding
        # (num_heads, total_q) -> (num_segments, num_heads, max_seqlen_q)
        lse = q_padding.pad(merged.lse.T).transpose(1, 2)
        probs = _probabilities(scores, lse)

        grad_out_padded = q_padding.pad(grad_out)
        # The gradient of the merged softmax over the scores of this block: dS = P * (dP - D), with
        # D = rowsum(dO * O) - dLSE.
        delta = (grad_out_padded * q_padding.pad(merged.out)).sum(dim=-1).transpose(1, 2)
        if grad_lse is not None:
            delta = delta - q_padding.pad(grad_lse.T).transpose(1, 2)
        grad_probs = torch.einsum("nqhd,nkhd->nhqk", grad_out_padded, scores.value)
        grad_scores = probs * (grad_probs - delta[..., None]) * queries.scale

        num_kv_heads = keys.key.shape[1]
        grad_query = torch.einsum("nhqk,nkhd->nqhd", grad_scores, scores.key)
        grad_key = _reduce_heads(torch.einsum("nhqk,nqhd->nkhd", grad_scores, scores.query), num_kv_heads)
        grad_value = _reduce_heads(torch.einsum("nhqk,nqhd->nkhd", probs, grad_out_padded), num_kv_heads)

        return SdpaGradients(
            query=q_padding.unpad(grad_query).to(queries.query.dtype),
            key=scores.k_padding.unpad(grad_key).to(keys.key.dtype),
            value=scores.k_padding.unpad(grad_value).to(keys.value.dtype),
            query_inputs=None,
            common_inputs=None,
        )
