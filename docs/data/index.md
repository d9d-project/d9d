# Data

## About

The `d9d.data` package provides PyTorch `Dataset` wrappers and helpers for distributed training. It covers length-based bucketing, sample concatenation, data-parallel sharding, padding, token pooling masks and the streams of microbatch packs.

## Why d9d Does Not Wrap Datasets Automatically

d9d provides explicit wrappers that you compose yourself. It does not inject samplers or wrap datasets behind your back, as some other frameworks do.

*   **Order of composition**: A data pipeline behaves differently depending on the order of its wrappers. For example, bucketing before sharding is not the same as sharding before bucketing. When you stack the wrappers yourself, you control this order.
*   **Per-dataset configuration**: Datasets have different physical limits. A dataset on network storage can need contiguous reads (`ShardIndexingMode.chunked`), while an in-memory dataset can use round-robin access (`ShardIndexingMode.sequential`). Explicit wrappers expose these options instead of hiding them in global trainer arguments.

## Bucketing

In sequence processing, the items of a batch often have different lengths. With random sampling, every batch is padded to its longest sequence, so compute is spent on padding tokens.

`BufferSortedDataset` reads a buffer of items, sorts it by item length and splits it into packs. Items in one pack, e.g. one microbatch, have similar lengths, which reduces padding. It then shuffles the packs and the items within each pack, so the data order is not strictly sorted. All ranks must use the same `seed`, so that their shards cover every item exactly once.

The underlying dataset must implement `DatasetImplementingItemLengthProtocol`, i.e. it must have an `item_length(index)` method. It returns the length of the item along its sequence dimension, e.g. the number of tokens, audio frames or image patches. `BufferSortedDataset` implements the protocol too, so other wrappers can stack on it.

## Sample Concatenation

Sample concatenation, also known as sequence packing, puts several samples into one row instead of padding each sample to the longest one. Attention stays within each sample: the attention layers take the boundaries of the samples and keep the samples separate. See [Variable-Length Attention](../nn/attention.md#variable-length-attention).

`SampleConcatDataset.from_item_lengths()` groups consecutive samples of a base dataset into rows of at most `max_length`. It adds samples to a row until the next sample does not fit, so it keeps the order of the base dataset. It reads the length of every sample when it builds the dataset. To shuffle the samples or group them by length, wrap the base dataset first, e.g. in `BufferSortedDataset`. The base dataset must implement `DatasetImplementingItemLengthProtocol` with the exact length of each sample.

A row is a `SampleRow`: the samples and their boundaries (`cu_seqlens` and `max_seqlen`). A row is a whole microbatch, so load it with a microbatch size of 1. The collator joins the samples of the row. `concat_collate` concatenates every tensor of the samples, so every tensor must have the sample length as its first dimension. To keep a value per sample, e.g. a class label, write a collator that stacks it. `AutoDataProvider` builds the rows and loads them with `microbatch: {name: concat, max_length: ...}`, see [Data Loading](../loop/interfaces/data.md#using-autodataprovider).

The task passes the boundaries to the model in `SequenceShared.varlen`. The `position_ids` must restart at every sample, and the labels must be shifted within each sample before the concatenation. Every attention layer of the model must take `varlen`, which the Qwen3 dense and MoE models of the catalogue do.

## Sharding

With data parallelism, each GPU processes a subset of the data. `ShardedDataset` is a deterministic view of one shard of the data, selected by the shard index (usually the data-parallel rank).

It supports:

*   **Sequential sharding**: Round-robin distribution (`0, 4, 8, ...` for rank 0 of 4).
*   **Chunked sharding**: Contiguous blocks (`0, 1, 2, ...` for rank 0).
*   **Optional padding**: All shards get the same length by repeating the last item. Without it, ranks with fewer items finish early, and the other ranks hang in collectives.

`shard_dataset_data_parallel` builds a `ShardedDataset` for the data-parallel dimension of a `DistributedContext`.

A `ShardedDataset` must be restored from a checkpoint with the same number of shards.

## Padding

Variable-length sequences must be padded to the same length before they can be stacked into a batch. `pad_stack_1d` pads and stacks 1D tensors. Use it to write a `collate_fn`.

## Token Pooling

`token_pooling_mask_from_attention_mask` builds a mask of the tokens to pool from an attention mask. `TokenPoolingType` selects the first token, the last non-padding token or all non-padding tokens. The `last` mode assumes right padding.

`token_pooling_mask_from_cu_seqlens` builds the mask for every sample of a concatenated row, so a classification or embedding head pools each sample separately.

## Microbatch Packing

`FixedCountMicrobatchPacker`, `PinMemoryMicrobatchPackStream` and `num_microbatches_for_global_batch` build the stream of microbatch packs that the training loop consumes. See [Data Loading](../loop/interfaces/data.md) for how to use them.

`build_device_pack_stream` hands the packs out on the device. With a positive prefetch factor, it copies the next packs on a side CUDA stream while the current step runs. See [Data Prefetching](../loop/train.md#data-prefetching).

## Usage

### Bucketing

```python
from torch.utils.data import Dataset
from d9d.data import BufferSortedDataset

class MyTextDataset(Dataset):
    def __init__(self, data: list[str]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    # Required by BufferSortedDataset.
    def item_length(self, index):
        return len(self.data[index])

# Shuffle the base dataset globally beforehand if possible.
raw_data = ["short", "very very very long phrase", "tiny", "medium size"] * 100
base_ds = MyTextDataset(raw_data)

# - buffer_size=100: sort 100 items at a time to find similar lengths
# - pack_size=4: group them into batches of 4.
sorted_ds = BufferSortedDataset(
    base_dataset=base_ds,
    buffer_size=100,
    pack_size=4,
    seed=42
)
```

### Sample Concatenation

```python
import torch
from torch.utils.data import Dataset
from d9d.data import ConcatenatedSamples, SampleConcatDataset, SampleRow, concat_collate
from d9d.models.io import SequenceShared
from d9d.nn.attention import VarlenMetadata

class MyTokenDataset(Dataset):
    def __init__(self, data: list[list[int]]):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        tokens = torch.tensor(self.data[index])
        # Positions restart in every sample.
        return {"input_ids": tokens, "position_ids": torch.arange(len(tokens))}

    # Required by SampleConcatDataset.from_item_lengths(). It must be the exact length of the sample.
    def item_length(self, index):
        return len(self.data[index])

rows = SampleConcatDataset.from_item_lengths(MyTokenDataset([[1, 2, 3], [4, 5], [6, 7, 8, 9]]), max_length=6)
batch: ConcatenatedSamples = concat_collate([rows[0]])
# batch.sample["input_ids"] is [[1, 2, 3, 4, 5]], batch.cu_seqlens is [0, 3, 5].

# In the task, pass the boundaries to the model.
shared = SequenceShared(
    position_ids=batch.sample["position_ids"],
    varlen=VarlenMetadata(cu_seqlens=batch.cu_seqlens, max_seqlen=batch.max_seqlen),
)

# A collator of your own can stack a value per sample instead of concatenating it.
def collate_with_labels(rows: list[SampleRow]) -> dict[str, torch.Tensor]:
    (row,) = rows
    return {
        "input_ids": torch.cat([sample["input_ids"] for sample in row.samples])[None],
        "labels": torch.stack([sample["label"] for sample in row.samples]),
    }
```

### Sharding for Data Parallelism

```python
import torch
from torch.utils.data import TensorDataset
from d9d.dist_context import DistributedContext
from d9d.data import shard_dataset_data_parallel, ShardIndexingMode

# The data-parallel size and rank come from the DistributedContext.
context: DistributedContext

base_ds = TensorDataset(torch.randn(100, 10))

sharded_ds = shard_dataset_data_parallel(
    dataset=base_ds,
    dist_context=context,
    # Optional parameters.
    indexing_mode=ShardIndexingMode.chunked,
    pad_to_equal_size_across_shards=True
)

print(f"I see {len(sharded_ds)} items.")
```

### Manual Sharding

```python
import torch
from torch.utils.data import TensorDataset
from d9d.dist_context import BASE_DOMAIN, BaseDim, DistributedContext
from d9d.data import ShardedDataset, ShardIndexingMode

# Take the data-parallel size and rank from the DistributedContext. Without parallelism, they are 1 and 0.
context: DistributedContext
dp_size = context.dim_size(BASE_DOMAIN, BaseDim.DP)
dp_rank = context.coordinate(BASE_DOMAIN, BaseDim.DP)

base_ds = TensorDataset(torch.randn(100, 10))

sharded_ds = ShardedDataset(
    dataset=base_ds,
    total_shards=dp_size,
    current_shard=dp_rank,
    indexing_mode=ShardIndexingMode.chunked,
    # Prevents hangs in collectives when shards have different lengths.
    pad_to_equal_size_across_shards=True
)

print(f"I am rank {dp_rank}, I see {len(sharded_ds)} items.")
```

### Padding

```python
import torch
from d9d.data import pad_stack_1d, PaddingSide1D

items = [
    torch.tensor([1, 2, 3]),
    torch.tensor([4]),
    torch.tensor([5, 6])
]

# 1. Right padding.
batch = pad_stack_1d(items, pad_value=0, padding_side=PaddingSide1D.right)

# 2. Left padding.
batch_left = pad_stack_1d(items, pad_value=0, padding_side=PaddingSide1D.left)

# 3. Padding to a multiple of 8, e.g. for kernel requirements or context-parallel sharding.
batch_aligned = pad_stack_1d(
    items,
    pad_value=0,
    pad_to_multiple_of=8
)
```

## API Reference

::: d9d.data
