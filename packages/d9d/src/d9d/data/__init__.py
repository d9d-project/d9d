"""Dataset wrappers and data utilities for distributed training."""

from .batch_iterator import (
    DevicePackStream,
    DirectDevicePackStream,
    FixedCountMicrobatchPacker,
    PinMemoryMicrobatchPackStream,
    PrefetchingDevicePackStream,
    build_device_pack_stream,
    num_microbatches_for_global_batch,
)
from .buffer_sorted import BufferSortedDataset, DatasetImplementingItemLengthProtocol
from .concat import ConcatenatedSamples, SampleConcatDataset, concat_collate, concat_samples
from .padding import PaddingSide1D, pad_stack_1d
from .pooling import TokenPoolingType, token_pooling_mask_from_attention_mask, token_pooling_mask_from_cu_seqlens
from .protocol import DataLoaderProtocol, MicrobatchPackStream
from .sharded import ShardedDataset, ShardIndexingMode, shard_dataset_data_parallel
from .types import CollateFn, MicrobatchPack

__all__ = [
    "BufferSortedDataset",
    "CollateFn",
    "ConcatenatedSamples",
    "DataLoaderProtocol",
    "DatasetImplementingItemLengthProtocol",
    "DevicePackStream",
    "DirectDevicePackStream",
    "FixedCountMicrobatchPacker",
    "MicrobatchPack",
    "MicrobatchPackStream",
    "PaddingSide1D",
    "PinMemoryMicrobatchPackStream",
    "PrefetchingDevicePackStream",
    "SampleConcatDataset",
    "ShardIndexingMode",
    "ShardedDataset",
    "TokenPoolingType",
    "build_device_pack_stream",
    "concat_collate",
    "concat_samples",
    "num_microbatches_for_global_batch",
    "pad_stack_1d",
    "shard_dataset_data_parallel",
    "token_pooling_mask_from_attention_mask",
    "token_pooling_mask_from_cu_seqlens",
]
