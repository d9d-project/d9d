"""Permutation of the tokens of a Mixture-of-Experts layer to their experts and back."""

from .function import moe_permute, moe_unpermute

__all__ = [
    "moe_permute",
    "moe_unpermute",
]
