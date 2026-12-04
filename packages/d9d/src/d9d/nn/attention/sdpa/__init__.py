"""Scaled dot-product attention over key blocks: the call types, ``sdpa()`` and the merge of key blocks.

The backends that compute each block are in ``d9d.nn.attention.sdpa.backend``.
"""

from .function import sdpa
from .merge import merge_sdpa_outputs, sdpa_sink_gradient
from .self_attention import self_attention
from .types import SdpaGradients, SdpaKeyBlock, SdpaOutput, SdpaQueries
from .window import AttentionWindow

__all__ = [
    "AttentionWindow",
    "SdpaGradients",
    "SdpaKeyBlock",
    "SdpaOutput",
    "SdpaQueries",
    "merge_sdpa_outputs",
    "sdpa",
    "sdpa_sink_gradient",
    "self_attention",
]
