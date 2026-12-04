import torch

from ..types import VarlenMetadata
from .backend import SdpaBackend
from .function import sdpa
from .types import SdpaKeyBlock, SdpaQueries
from .window import AttentionWindow


def self_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    varlen: VarlenMetadata | None,
    window: AttentionWindow,
    scale: float,
    backend: SdpaBackend[None, None],
) -> torch.Tensor:
    """Computes the attention of a batch over its own keys with one window.

    Args:
        query: Shape: ``(batch, seq_len, num_heads, head_dim)``.
        key: Shape: ``(batch, seq_len, num_kv_heads, head_dim)``.
        value: Shape: ``(batch, seq_len, num_kv_heads, v_head_dim)``.
        varlen: The segment boundaries of a concatenated row, or ``None`` if every row is one segment.
        window: The keys of its segment that a query sees.
        scale: The softmax scaling factor.
        backend: The backend that computes attention.

    Returns:
        The attention output. Shape: ``(batch, seq_len, num_heads, v_head_dim)``.
    """
    batch, seq_len = query.shape[:2]
    if varlen is None:
        cu_seqlens = torch.arange(0, (batch + 1) * seq_len, seq_len, dtype=torch.int32, device=query.device)
        varlen = VarlenMetadata(cu_seqlens=cu_seqlens, max_seqlen=seq_len)

    queries = SdpaQueries(
        query=query.flatten(0, 1),
        cu_seqlens_q=varlen.cu_seqlens,
        max_seqlen_q=varlen.max_seqlen,
        scale=scale,
        query_inputs=None,
        common_inputs=None,
    )
    keys = SdpaKeyBlock(
        key=key.flatten(0, 1),
        value=value.flatten(0, 1),
        cu_seqlens_k=varlen.cu_seqlens,
        max_seqlen_k=varlen.max_seqlen,
        keys_behind=0,
        window=window,
    )
    return sdpa(queries, [keys], backend).out.unflatten(0, (batch, seq_len))
