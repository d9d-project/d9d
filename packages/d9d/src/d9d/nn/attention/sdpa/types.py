import dataclasses

import torch

from d9d.pytree import TensorTree


@dataclasses.dataclass
class SdpaQueries:
    """The queries of an attention computation.

    Attributes:
        query: Shape: ``(total_q, num_heads, head_dim)``.
        cu_seqlens_q: The first query of each segment, then ``total_q``, in ``torch.int32`` on the device.
            Shape: ``(num_segments + 1,)``.
        max_seqlen_q: The largest number of queries of a segment.
        scale: The softmax scaling factor.
        query_inputs: Extra kernel inputs per query and head, or ``None``. Every tensor of the PyTree has the shape
            ``(total_q, num_heads, ...)``.
        common_inputs: Extra kernel inputs shared by all queries, without a head dimension, or ``None``.
    """

    query: torch.Tensor
    cu_seqlens_q: torch.Tensor
    max_seqlen_q: int
    scale: float
    query_inputs: TensorTree | None = None
    common_inputs: TensorTree | None = None


@dataclasses.dataclass
class SdpaKeyBlock:
    """Keys and values that the queries attend to with one window.

    Segment ``i`` of the keys belongs to segment ``i`` of the queries, and both have consecutive positions.

    Attributes:
        key: Shape: ``(total_k, num_kv_heads, head_dim)``.
        value: Shape: ``(total_k, num_kv_heads, v_head_dim)``.
        cu_seqlens_k: The first key of each segment, then ``total_k``, in ``torch.int32`` on the device.
            Shape: ``(num_segments + 1,)``.
        max_seqlen_k: The largest number of keys of a segment.
        end_distance: The position of the last query minus the position of the last key, the same for every segment
            with keys.
        window_size: The keys of its segment that a query sees, as ``(left, right)``.
    """

    key: torch.Tensor
    value: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_k: int
    end_distance: int
    window_size: tuple[int | None, int | None]


@dataclasses.dataclass
class SdpaOutput:
    """The result of attention.

    Attributes:
        out: Shape: ``(total_q, num_heads, v_head_dim)``.
        lse: The log-sum-exp of the scaled scores of the visible keys and the sink, in ``torch.float32``.
            Shape: ``(num_heads, total_q)``.
    """

    out: torch.Tensor
    lse: torch.Tensor


@dataclasses.dataclass
class SdpaGradients:
    """The gradients that flow through one key block.

    Attributes:
        query: Shape: ``(total_q, num_heads, head_dim)``.
        key: Shape: ``(total_k, num_kv_heads, head_dim)``.
        value: Shape: ``(total_k, num_kv_heads, v_head_dim)``.
        query_inputs: The gradients of ``SdpaQueries.query_inputs``, with the same structure, or ``None``.
        common_inputs: The gradients of ``SdpaQueries.common_inputs`` of this call only, with the same structure,
            or ``None``.
    """

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    query_inputs: TensorTree | None = None
    common_inputs: TensorTree | None = None
