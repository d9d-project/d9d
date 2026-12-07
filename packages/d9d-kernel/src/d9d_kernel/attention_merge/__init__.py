"""Fused kernels that merge attention results over disjoint keys by their log-sum-exp."""

from .op import attention_sink_gradient, merge_attention

__all__ = [
    "attention_sink_gradient",
    "merge_attention",
]
