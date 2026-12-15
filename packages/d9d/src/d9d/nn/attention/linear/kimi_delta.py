import math

import torch
from fla.ops.kda import chunk_kda
from torch import nn

from ...late_init import ModuleLateInit
from ...normalization import RMSNorm
from ..types import VarlenMetadata
from .gated_deltanet import CausalShortDepthwiseConv1d


class KimiDeltaAttention(nn.Module, ModuleLateInit):
    """Kimi Delta Attention (KDA) linear attention layer with per-channel decay.

    The layer runs these steps:

    1.  Linear projections for Q, K, V, the low-rank decay gate, the write strength (beta) and the low-rank output gate.
    2.  Causal short depthwise convolution on Q, K and V.
    3.  Chunked Kimi delta rule with per-key-channel decay and optional L2 normalization of Q and K.
    4.  Per-head RMSNorm, sigmoid output gating and output projection.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        norm_eps: float = 1e-6,
        conv_size: int = 4,
        use_qk_l2norm: bool = True,
    ) -> None:
        """Constructs the ``KimiDeltaAttention`` object.

        Args:
            hidden_size: Hidden size.
            num_heads: Number of attention heads.
            head_dim: Dimensionality of a single attention head.
            norm_eps: Epsilon for the output RMSNorm.
            conv_size: Kernel size of the short causal convolution.
            use_qk_l2norm: Whether to L2-normalize Q and K inside the kernel.

        Raises:
            ValueError: If any layer dimension is not positive.
        """
        super().__init__()

        if min(hidden_size, num_heads, head_dim, conv_size) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_heads ({num_heads}), head_dim ({head_dim}) and "
                f"conv_size ({conv_size}) must be positive."
            )

        self._num_heads = num_heads
        self._head_dim = head_dim
        self._width = num_heads * head_dim
        self._use_qk_l2norm = use_qk_l2norm

        self.qkv_proj = nn.Linear(hidden_size, 3 * self._width, bias=False)
        self.qkv_conv1d = CausalShortDepthwiseConv1d(3 * self._width, conv_size)

        self.f_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.f_b_proj = nn.Linear(head_dim, self._width, bias=False)
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self._width, dtype=torch.float32))

        self.b_proj = nn.Linear(hidden_size, num_heads, bias=False)

        self.g_a_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.g_b_proj = nn.Linear(head_dim, self._width, bias=False)

        self.out_norm = RMSNorm(head_dim, eps=norm_eps)
        self.o_proj = nn.Linear(self._width, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        varlen: VarlenMetadata | None = None,
    ) -> torch.Tensor:
        """Computes Kimi Delta Attention.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            attention_mask: Optional padding mask. Masked positions are zeroed before projection.
                Shape: ``(batch, seq_len)``.
            varlen: The segment boundaries of a concatenated row, or ``None``. With it, the
                convolution and the recurrent state restart at every segment.

        Returns:
            Output tensor. Shape: ``(batch, seq_len, hidden_size)``.
        """
        batch, seq_len, _ = hidden_states.shape

        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(-1)

        qkv = self.qkv_conv1d(self.qkv_proj(hidden_states), varlen=varlen)
        q, k, v = (
            part.reshape(batch, seq_len, self._num_heads, self._head_dim)
            for part in torch.split(qkv, self._width, dim=-1)
        )

        gate = self.f_b_proj(self.f_a_proj(hidden_states)).view(batch, seq_len, self._num_heads, self._head_dim)
        beta = torch.sigmoid(self.b_proj(hidden_states).float())

        out, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=beta,
            A_log=self.A_log.float(),
            dt_bias=self.dt_bias.float(),
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=self._use_qk_l2norm,
            use_gate_in_kernel=True,
            cu_seqlens=varlen.cu_seqlens if varlen is not None else None,
        )

        out = self.out_norm(out).reshape(batch, seq_len, -1)
        out = out * torch.sigmoid(self.g_b_proj(self.g_a_proj(hidden_states)))
        return self.o_proj(out)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Resets module parameters."""
        self.qkv_proj.reset_parameters()
        self.qkv_conv1d.reset_parameters()
        self.f_a_proj.reset_parameters()
        self.f_b_proj.reset_parameters()
        self.b_proj.reset_parameters()
        self.g_a_proj.reset_parameters()
        self.g_b_proj.reset_parameters()
        self.out_norm.reset_parameters()
        self.o_proj.reset_parameters()

        a_log = torch.empty(self.A_log.shape, device=self.A_log.device, dtype=torch.float32).uniform_(1.0, 16.0).log()
        self.A_log.copy_(a_log)

        dt = (
            torch.empty(self.dt_bias.shape, device=self.dt_bias.device, dtype=torch.float32)
            .uniform_(math.log(0.001), math.log(0.1))
            .exp()
        )
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
