"""The MoE permutation that d9d used before d9d_kernel.moe_permute, vendored from Megatron-LM and TransformerEngine.

The benchmark compares d9d_kernel.moe_permute with it. Nothing else may import it.
"""

from .indices_to_multihot import fused_indices_to_multihot
from .permute_with_probs import moe_permute_with_probs, moe_unpermute_mask

__all__ = [
    "fused_indices_to_multihot",
    "moe_permute_with_probs",
    "moe_unpermute_mask",
]
