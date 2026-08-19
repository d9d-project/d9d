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
from .buffer_sorted import BufferSortedDataset, DatasetImplementingSortKeyProtocol
from .padding import PaddingSide1D, pad_stack_1d
from .pooling import TokenPoolingType, token_pooling_mask_from_attention_mask
from .protocol import DataLoaderProtocol, MicrobatchPackStream
from .sequence_packing import (
    DatasetImplementingSampleLengthProtocol,
    PackedSequence,
    SequencePackingDataset,
    StreamingSequencePackingDataset,
    pack_collate,
    pack_samples,
)
from .sharded import ShardedDataset, ShardIndexingMode, shard_dataset_data_parallel
from .types import CollateFn, MicrobatchPack

__all__ = [
    "BufferSortedDataset",
    "CollateFn",
    "DataLoaderProtocol",
    "DatasetImplementingSampleLengthProtocol",
    "DatasetImplementingSortKeyProtocol",
    "DevicePackStream",
    "DirectDevicePackStream",
    "FixedCountMicrobatchPacker",
    "MicrobatchPack",
    "MicrobatchPackStream",
    "PackedSequence",
    "PaddingSide1D",
    "PinMemoryMicrobatchPackStream",
    "PrefetchingDevicePackStream",
    "SequencePackingDataset",
    "ShardIndexingMode",
    "ShardedDataset",
    "StreamingSequencePackingDataset",
    "TokenPoolingType",
    "build_device_pack_stream",
    "num_microbatches_for_global_batch",
    "pack_collate",
    "pack_samples",
    "pad_stack_1d",
    "shard_dataset_data_parallel",
    "token_pooling_mask_from_attention_mask",
]
