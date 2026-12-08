import math

import torch
import torch.nn.functional as F
from fla.ops.kda import chunk_kda
from fla.ops.kda.naive import naive_recurrent_kda
from torch import nn

from ...late_init import ModuleLateInit
from ...normalization import RMSNorm
from ..types import VarlenMetadata
from .gated_deltanet import CausalShortDepthwiseConv1d


class KimiDeltaAttention(nn.Module, ModuleLateInit):
    """The Kimi Linear attention with a separate decay for every key channel."""

    def __init__(
        self, hidden_size: int, num_heads: int, head_dim: int, conv_kernel_size: int = 4, norm_eps: float = 1e-6
    ) -> None:
        """Constructs the ``KimiDeltaAttention`` object.

        Args:
            hidden_size: Model hidden dimension.
            num_heads: Number of attention heads.
            head_dim: Dimension of a single attention head.
            conv_kernel_size: Kernel size of the causal short convolution over the queries, keys and values.
            norm_eps: Epsilon for the RMSNorm applied to the output of each head.

        Raises:
            ValueError: If any layer dimension is non-positive.
        """
        super().__init__()
        if min(hidden_size, num_heads, head_dim, conv_kernel_size) < 1:
            raise ValueError(
                f"hidden_size ({hidden_size}), num_heads ({num_heads}), head_dim ({head_dim}) and "
                f"conv_kernel_size ({conv_kernel_size}) must be positive."
            )
        self._head_dim = head_dim
        width = num_heads * head_dim
        self.qkv_proj = nn.Linear(hidden_size, 3 * width, bias=False)
        self.conv = CausalShortDepthwiseConv1d(3 * width, conv_kernel_size)
        self.beta_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.f_a = nn.Linear(hidden_size, head_dim, bias=False)
        self.f_b = nn.Linear(head_dim, width, bias=False)
        self.a_log = nn.Parameter(torch.empty(num_heads))
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.g_a = nn.Linear(hidden_size, head_dim, bias=False)
        self.g_b = nn.Linear(head_dim, width, bias=False)
        self.norm = RMSNorm(head_dim, eps=norm_eps)
        self.o_proj = nn.Linear(width, hidden_size, bias=False)
        self.reset_parameters()

    def forward(self, hidden_states: torch.Tensor, varlen: VarlenMetadata | None = None) -> torch.Tensor:
        """Returns the projected recurrent output, resetting convolution and state at packed boundaries.

        Args:
            hidden_states: Input tensor. Shape: ``(batch, seq_len, hidden_size)``.
            varlen: The segment boundaries of a concatenated row, or ``None`` if every row is one segment.

        Returns:
            The attention output. Shape: ``(batch, seq_len, hidden_size)``.
        """
        x = hidden_states
        qkv = self.qkv_proj(x)
        if not x.size(0) or not x.size(1):
            empty_loss = sum((p.flatten()[:0].sum() for p in self.parameters()), x.new_zeros(()))
            return (x + empty_loss).to(qkv.dtype)
        gate = self.f_b(self.f_a(x)).unflatten(-1, (-1, self._head_dim))
        beta = self.beta_proj(x).float().sigmoid()
        if (
            qkv.device.type == "cuda"
            and torch.version.hip is None
            and torch.cuda.get_device_capability(qkv.device)[0] >= 8
            and qkv.dtype in {torch.float16, torch.bfloat16}
            and self._head_dim <= 256
        ):
            if varlen is not None:
                # FLA kernels index nonempty documents in the packed token stream.
                varlen = VarlenMetadata(varlen.cu_seqlens.unique_consecutive(), varlen.max_seqlen)
            q, k, v = self.conv(qkv, varlen=varlen).unflatten(-1, (-1, self._head_dim)).chunk(3, dim=2)
            out, _ = chunk_kda(
                q,
                k,
                v,
                gate,
                beta,
                use_gate_in_kernel=True,
                A_log=self.a_log.float(),
                dt_bias=self.dt_bias.float(),
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=varlen.cu_seqlens if varlen is not None else None,
            )
        else:
            lengths = [x.size(1)] if varlen is None else varlen.cu_seqlens.diff().tolist()
            decay = -self.a_log.float().exp()[:, None] * F.softplus(
                gate.float() + self.dt_bias.float().view(-1, self._head_dim)
            )
            pieces = []
            for part, g, b in zip(qkv.split(lengths, 1), decay.split(lengths, 1), beta.split(lengths, 1), strict=True):
                if not part.size(1):
                    continue
                weight = self.conv.weight.unsqueeze(1)
                convolved = F.conv1d(
                    F.pad(part.transpose(1, 2), (weight.size(2) - 1, 0)), weight, groups=weight.size(0)
                )
                q, k, v = F.silu(convolved.transpose(1, 2)).unflatten(-1, (-1, self._head_dim)).chunk(3, 2)
                q, k = (z.float() * torch.rsqrt(z.float().square().sum(-1, keepdim=True) + 1e-6) for z in (q, k))
                recurrent, _ = naive_recurrent_kda(q, k, v, g, b)
                pieces.append(recurrent)
            out = torch.cat(pieces, 1)
        normed = self.norm(out).flatten(2)
        return self.o_proj(normed * self.g_b(self.g_a(x)).sigmoid())

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Initializes the projections, head decay rates and per-channel time steps."""
        for module in (
            self.qkv_proj,
            self.conv,
            self.beta_proj,
            self.f_a,
            self.f_b,
            self.g_a,
            self.g_b,
            self.norm,
            self.o_proj,
        ):
            module.reset_parameters()
        self.a_log.copy_(torch.empty_like(self.a_log, dtype=torch.float32).uniform_(1, 16).log())
        dt = torch.empty_like(self.dt_bias, dtype=torch.float32).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
