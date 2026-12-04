import torch

from ...types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from ..config import SdpaParameters, TorchSdpaBackendConfig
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

_NAME = "PyTorch"
# The kernel needs a head dimension that is a multiple of 8.
_HEAD_DIM_MULTIPLE = 8


class TorchSdpa(SdpaBackend[None, None]):
    """Scaled dot-product attention that uses the FlashAttention 2 kernel built into PyTorch.

    The backend calls the aten operators directly, because ``torch.nn.attention.varlen_attn()`` takes no merged
    output in its backward pass. The kernel needs a GPU of compute capability 8.0 or higher and ``torch.float16`` or
    ``torch.bfloat16`` inputs. It runs a window only if ``-right <= keys_behind <= left`` and takes no gradient of
    the log-sum-exp.
    """

    @classmethod
    def serves(cls, params: SdpaParameters) -> bool:
        return flash2_serves(params)

    def __init__(self, config: TorchSdpaBackendConfig, params: SdpaParameters) -> None:
        """Constructs the ``TorchSdpa`` object.

        Args:
            config: Backend configuration.
            params: Structural layer parameters.

        Raises:
            ValueError: If the backend cannot serve ``params`` at ``keys_behind`` 0.
        """
        check_flash2_params(params, _NAME)

    def forward(self, queries: SdpaQueries[None, None], keys: SdpaKeyBlock) -> SdpaOutput:
        if queries.query.dtype not in {torch.float16, torch.bfloat16}:
            raise ValueError(
                f"The PyTorch backend needs torch.float16 or torch.bfloat16 inputs, but the queries are "
                f"{queries.query.dtype}. Use the eager backend."
            )
        left, right = flash2_args_for(queries, keys, _NAME)
        head_dim = kernel_head_dim(queries, keys, _HEAD_DIM_MULTIPLE)

        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            pad_head_dim(queries.query, head_dim),
            pad_head_dim(keys.key, head_dim),
            pad_head_dim(keys.value, head_dim),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            return_debug_mask=False,
            scale=queries.scale,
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
        # Without dropout the kernel reads no random state, so the state is zeros, as in varlen_attn().
        rng_state = torch.zeros(2, dtype=torch.uint64, device=queries.query.device)
        unused = torch.empty(0, device=queries.query.device)
        # ruff: ignore[private-member-access] - varlen_attn() takes no merged output in its backward pass
        grad_query, grad_key, grad_value = torch.ops.aten._flash_attention_backward(
            pad_head_dim(grad_out.to(dtype), head_dim),
            pad_head_dim(queries.query, head_dim),
            pad_head_dim(keys.key, head_dim),
            pad_head_dim(keys.value, head_dim),
            pad_head_dim(merged.out.to(dtype), head_dim),
            lse_to_flash2(merged.lse),
            queries.cu_seqlens_q,
            keys.cu_seqlens_k,
            queries.max_seqlen_q,
            keys.max_seqlen_k,
            dropout_p=0.0,
            is_causal=False,
            rng_state=rng_state,
            unused=unused,
            scale=queries.scale,
            window_size_left=left,
            window_size_right=right,
        )
        return SdpaGradients(
            query=grad_query[..., : queries.query.shape[-1]],
            key=grad_key[..., : keys.key.shape[-1]],
            value=grad_value[..., : keys.value.shape[-1]],
            query_inputs=None,
            common_inputs=None,
        )
