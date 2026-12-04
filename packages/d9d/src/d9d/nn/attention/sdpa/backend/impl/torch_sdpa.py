import torch

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..protocol import SdpaBackend
from .flash2_kernel import Flash2Call, lse_from_flash2, lse_to_flash2, reject_lse_gradient
from .padding import pad_last_dim, unpad_last_dim

_NAME = "PyTorch"


class TorchSdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses the FlashAttention 2 kernel built into PyTorch.

    The kernel needs a GPU of compute capability 8.0 or higher and ``torch.float16`` or ``torch.bfloat16`` inputs.
    It runs a window only if ``-right <= keys_behind <= left`` and takes no gradient of the log-sum-exp.
    """

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        call = Flash2Call.build(queries, keys, _NAME)
        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.head_dim),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=queries.scale,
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
        # Without dropout the kernel reads no random state, so the state is zeros, as in varlen_attn().
        rng_state = torch.zeros(2, dtype=torch.uint64, device=queries.query.device)
        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        grad_query, grad_key, grad_value = torch.ops.aten._flash_attention_backward(
            pad_last_dim(grad_out.to(dtype), call.head_dim),
            pad_last_dim(queries.query, call.head_dim),
            pad_last_dim(keys.key, call.head_dim),
            pad_last_dim(keys.value, call.head_dim),
            pad_last_dim(merged.out.to(dtype), call.head_dim),
            lse_to_flash2(merged.lse),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            rng_state=rng_state,
            unused=torch.empty(0, device=queries.query.device),
            scale=queries.scale,
            window_size_left=call.left,
            window_size_right=call.right,
        )
        return SdpaGradients(
            query=grad_query[..., : queries.query.shape[-1]],
            key=grad_key[..., : keys.key.shape[-1]],
            value=grad_value[..., : keys.value.shape[-1]],
            query_inputs=None,
            common_inputs=None,
        )
