import torch

# The public autograd functions of FlashAttention 2 save their own output for the backward pass. Only the internal
# functions take the merged output and log-sum-exp.
# ruff: ignore[import-private-name] - only the internal functions take a merged result in the backward pass
from flash_attn.flash_attn_interface import _flash_attn_varlen_backward, _flash_attn_varlen_forward

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..config import FlashAttention2SdpaBackendConfig, SdpaParameters
from ..protocol import SdpaBackend
from .flash_window import flash2_serves
from .kernel_inputs import (
    check_flash2_params,
    flash2_args_for,
    kernel_head_dim,
    lse_from_flash2,
    lse_to_flash2,
    pad_head_dim,
    reject_lse_gradient,
    unpad_head_dim,
)

_NAME = "FlashAttention 2"
# The kernel needs a head dimension that is a multiple of 8.
_HEAD_DIM_MULTIPLE = 8


class FlashAttention2Sdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses FlashAttention 2.

    The kernel runs a window only if ``-right <= keys_behind <= left`` and takes no gradient of the log-sum-exp.
    """

    @classmethod
    def serves(cls, params: SdpaParameters) -> bool:
        return flash2_serves(params)

    def __init__(self, config: FlashAttention2SdpaBackendConfig, params: SdpaParameters) -> None:
        """Constructs the ``FlashAttention2Sdpa`` object.

        Args:
            config: Backend configuration.
            params: Structural layer parameters.

        Raises:
            ValueError: If the backend cannot serve ``params`` at ``keys_behind`` 0.
        """
        check_flash2_params(params, _NAME)

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        left, right = flash2_args_for(queries, keys, _NAME)
        head_dim = kernel_head_dim(queries, keys, _HEAD_DIM_MULTIPLE)

        out, lse, _, _ = _flash_attn_varlen_forward(
            pad_head_dim(queries.query, head_dim),
            pad_head_dim(keys.key, head_dim),
            pad_head_dim(keys.value, head_dim),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            softmax_scale=queries.scale,
            causal=False,
            window_size_left=left,
            window_size_right=right,
        )
        return SdpaOutput(out=unpad_head_dim(out, keys.value.shape[-1]), lse=lse_from_flash2(lse))

    def backward(
        self,
        queries: SdpaQueries[None, None],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[None, None]:
        reject_lse_gradient(grad_lse, _NAME)
        left, right = flash2_args_for(queries, keys, _NAME)
        head_dim = kernel_head_dim(queries, keys, _HEAD_DIM_MULTIPLE)

        dtype = queries.query.dtype
        query = pad_head_dim(queries.query, head_dim)
        key = pad_head_dim(keys.key, head_dim)
        value = pad_head_dim(keys.value, head_dim)
        grad_query = torch.empty_like(query)
        grad_key = torch.empty_like(key)
        grad_value = torch.empty_like(value)
        _flash_attn_varlen_backward(
            pad_head_dim(grad_out.to(dtype), head_dim),
            query,
            key,
            value,
            pad_head_dim(merged.out.to(dtype), head_dim),
            lse_to_flash2(merged.lse),
            grad_query,
            grad_key,
            grad_value,
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            softmax_scale=queries.scale,
            causal=False,
            window_size_left=left,
            window_size_right=right,
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
        )
        return SdpaGradients(
            query=grad_query[..., : queries.query.shape[-1]],
            key=grad_key[..., : keys.key.shape[-1]],
            value=grad_value[..., : keys.value.shape[-1]],
            query_inputs=None,
            common_inputs=None,
        )
