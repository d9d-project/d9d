import torch

# The public autograd functions of FlashAttention 2 save their own output for the backward pass. Only the internal
# functions take the merged output and log-sum-exp.
# ruff: ignore[import-private-name] - only the internal functions take a merged result in the backward pass
from flash_attn.flash_attn_interface import _flash_attn_varlen_backward, _flash_attn_varlen_forward

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..protocol import SdpaBackend
from .flash2_kernel import Flash2Call, lse_from_flash2, lse_to_flash2, reject_lse_gradient
from .padding import pad_last_dim, unpad_last_dim

_NAME = "FlashAttention 2"


class FlashAttention2Sdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses FlashAttention 2.

    The kernel needs ``torch.float16`` or ``torch.bfloat16`` inputs. It runs a window only if
    ``-right <= keys_behind <= left`` and takes no gradient of the log-sum-exp.
    """

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        call = Flash2Call.build(queries, keys, _NAME)
        out, lse, _, _ = _flash_attn_varlen_forward(
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.head_dim),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            softmax_scale=queries.scale,
            causal=False,
            window_size_left=call.left,
            window_size_right=call.right,
        )
        return SdpaOutput(out=unpad_last_dim(out, keys.value.shape[-1]), lse=lse_from_flash2(lse))

    def backward(
        self,
        queries: SdpaQueries[None, None],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[None, None]:
        reject_lse_gradient(grad_lse, _NAME)
        call = Flash2Call.build(queries, keys, _NAME)
        dtype = queries.query.dtype
        query = pad_last_dim(queries.query, call.head_dim)
        key = pad_last_dim(keys.key, call.head_dim)
        value = pad_last_dim(keys.value, call.head_dim)
        grad_query, grad_key, grad_value = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
        _flash_attn_varlen_backward(
            pad_last_dim(grad_out.to(dtype), call.head_dim),
            query,
            key,
            value,
            pad_last_dim(merged.out.to(dtype), call.head_dim),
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
            window_size_left=call.left,
            window_size_right=call.right,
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
