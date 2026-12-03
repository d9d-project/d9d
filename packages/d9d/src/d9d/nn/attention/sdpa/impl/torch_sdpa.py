import contextlib
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend
from torch.nn.attention.varlen import varlen_attn

from ...types import VarlenMetadata
from ..config import SdpaParameters, TorchSdpaBackendConfig, TorchSdpaBackendType
from ..protocol import SdpaBackend


def _backend_type_to_torch(backend: TorchSdpaBackendType) -> SDPBackend:
    match backend:
        case TorchSdpaBackendType.MATH:
            return SDPBackend.MATH
        case TorchSdpaBackendType.FLASH_ATTENTION:
            return SDPBackend.FLASH_ATTENTION
        case TorchSdpaBackendType.EFFICIENT_ATTENTION:
            return SDPBackend.EFFICIENT_ATTENTION
        case TorchSdpaBackendType.CUDNN_ATTENTION:
            return SDPBackend.CUDNN_ATTENTION
        case _:
            raise ValueError(f"Unknown torch SDPA backend type ({backend}).")


class TorchSdpa(nn.Module, SdpaBackend):
    """Scaled dot-product attention that uses ``torch.nn.functional.scaled_dot_product_attention``.

    With ``varlen``, the backend uses ``torch.nn.attention.varlen.varlen_attn`` instead, which supports only fp16 and
    bf16 inputs and ignores ``backends`` of the config.
    """

    def __init__(self, config: TorchSdpaBackendConfig, params: SdpaParameters) -> None:
        """Constructs the ``TorchSdpa`` object.

        Args:
            config: Backend configuration.
            params: Structural layer parameters.

        Raises:
            ValueError: If ``params`` enables learnable sinks or a sliding window.
        """
        super().__init__()

        if params.num_sinks is not None:
            raise ValueError(
                f"The PyTorch SDPA backend does not support learnable sinks, but num_sinks ({params.num_sinks}) "
                f"is set. Use the FlashAttention 4 or eager backend."
            )

        if params.window_size != (None, None):
            raise ValueError(
                f"The PyTorch SDPA backend does not support sliding window attention, but window_size "
                f"({params.window_size}) is set. Use the FlashAttention 4, FlashAttention 2 or eager backend."
            )

        if config.backends is not None:
            self._backends = [_backend_type_to_torch(backend) for backend in config.backends]
        else:
            self._backends = None

    def forward(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        varlen: VarlenMetadata | None,
        is_causal: bool,
        scale: float,
    ) -> torch.Tensor:
        if varlen is not None:
            return self._varlen_forward(
                query_states, key_states, value_states, attention_mask, varlen, is_causal, scale
            )

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        ctx = torch.nn.attention.sdpa_kernel(self._backends) if self._backends is not None else contextlib.nullcontext()
        is_gqa = query_states.shape[1] != key_states.shape[1]

        with ctx:
            out = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=is_gqa,
                attn_mask=attention_mask,
            )

        out = out.transpose(1, 2).contiguous()

        return out

    @staticmethod
    def _varlen_forward(
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        varlen: VarlenMetadata,
        is_causal: bool,
        scale: float,
    ) -> torch.Tensor:
        if attention_mask is not None:
            raise ValueError(
                "The PyTorch SDPA backend does not support an explicit attention mask together with varlen. "
                "Pass attention_mask=None or use the eager backend."
            )

        # The varlen kernel takes the tokens without the batch dimension and expresses causality as a window.
        out = varlen_attn(
            query_states.squeeze(0),
            key_states.squeeze(0),
            value_states.squeeze(0),
            cu_seq_q=varlen.cu_seqlens,
            cu_seq_k=varlen.cu_seqlens,
            max_q=varlen.max_seqlen,
            max_k=varlen.max_seqlen,
            scale=scale,
            window_size=(-1, 0) if is_causal else (-1, -1),
            enable_gqa=query_states.shape[2] != key_states.shape[2],
        )
        return cast(torch.Tensor, out).unsqueeze(0)
