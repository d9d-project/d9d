import contextlib

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend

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
    """Scaled dot-product attention that uses ``torch.nn.functional.scaled_dot_product_attention``."""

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
            raise ValueError(
                "The PyTorch SDPA backend does not support varlen. "
                "Use the FlashAttention 4, FlashAttention 2 or eager backend."
            )

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        backends = self._backends
        output_dtype = query_states.dtype
        # Efficient SDPA requires a bias in the operand dtype. Preserve finite FP32 biases
        # (e.g. -1e5 in FP16 training) without rounding them to an exclusion.
        if (
            query_states.is_cuda
            and attention_mask is not None
            and attention_mask.dtype == torch.float32
            and output_dtype in {torch.bfloat16, torch.float16}
        ):
            supported = [
                backend
                for backend, enabled in (
                    (SDPBackend.CUDNN_ATTENTION, torch.backends.cuda.cudnn_sdp_enabled()),
                    (SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled()),
                )
                if (backend in backends if backends is not None else enabled)
            ]
            if supported:
                backends = supported
            else:
                query_states, key_states, value_states = (
                    state.float() for state in (query_states, key_states, value_states)
                )

        ctx = torch.nn.attention.sdpa_kernel(backends) if backends is not None else contextlib.nullcontext()
        is_gqa = query_states.shape[1] != key_states.shape[1]

        with (
            ctx,
            torch.autocast(query_states.device.type, enabled=False)
            if query_states.dtype != output_dtype
            else contextlib.nullcontext(),
        ):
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

        return out.to(output_dtype) if query_states.dtype != output_dtype else out
