import dataclasses
from collections.abc import Sequence
from typing import Any, Generic, TypeVar, cast

import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import Dataset

from d9d.pytree import TensorTree, tree_flatten, tree_unflatten

from .buffer_sorted import DatasetImplementingItemLengthProtocol

TSample = TypeVar("TSample", bound=TensorTree)


@dataclasses.dataclass
class SampleRow(Generic[TSample]):
    """Consecutive samples that form one concatenated row, with the boundaries of the samples.

    A collator turns the row into a microbatch. ``concat_collate`` concatenates every tensor of the samples. A
    collator of your own can also stack some tensors, e.g. one class label per sample.

    Attributes:
        samples: The samples of the row, in order.
        cu_seqlens: The start of each sample followed by the length of the row, in ``torch.int32``.
            Shape: ``(num_samples + 1,)``.
        max_seqlen: The length of the longest sample.
    """

    samples: list[TSample]
    cu_seqlens: torch.Tensor
    max_seqlen: int


@dataclasses.dataclass
class ConcatenatedSamples(Generic[TSample]):
    """A microbatch of one row that concatenates its samples, with the boundaries of the samples.

    Attributes:
        sample: The samples concatenated along their first dimension, with a batch dimension of size 1 in front. It
            has the structure of one sample.
        cu_seqlens: The start of each sample followed by the length of the row, in ``torch.int32``.
            Shape: ``(num_samples + 1,)``.
        max_seqlen: The length of the longest sample.
    """

    sample: TSample
    cu_seqlens: torch.Tensor
    max_seqlen: int


def concat_collate(rows: Sequence[SampleRow[TSample]]) -> ConcatenatedSamples[TSample]:
    """Collates one row into a microbatch that concatenates every tensor of its samples.

    Use it with a microbatch size of 1: the row is the microbatch. Every tensor of a sample must have the sample
    length as its first dimension. A tensor that restarts in every sample, such as ``position_ids``, restarts at
    every sample of the row.

    Args:
        rows: The rows of the microbatch.

    Returns:
        The concatenated samples and their boundaries.

    Raises:
        ValueError: If ``rows`` does not contain exactly one row, the samples have different structures, or the first
            dimension of a tensor is not the length of its sample.
    """
    if len(rows) != 1:
        raise ValueError(
            f"A microbatch must contain one concatenated row, but got ({len(rows)}). Set the microbatch size to 1."
        )

    row = rows[0]
    lengths = row.cu_seqlens.diff().tolist()
    _, spec = tree_flatten(row.samples[0])
    all_leaves = []
    for index, (sample, length) in enumerate(zip(row.samples, lengths, strict=True)):
        leaves, sample_spec = tree_flatten(sample)
        if sample_spec != spec:
            raise ValueError(
                f"The sample at index ({index}) of the row has the structure ({sample_spec}), but the first sample "
                f"has ({spec})."
            )
        for leaf in cast(list[torch.Tensor], leaves):
            if leaf.ndim == 0 or leaf.shape[0] != length:
                raise ValueError(
                    f"Every tensor of the sample at index ({index}) of the row must have the sample length ({length}) "
                    f"as its first dimension, but a tensor has shape ({tuple(leaf.shape)}). To stack tensors of the "
                    f"samples, write your own collator."
                )
        all_leaves.append(leaves)

    concatenated = [torch.cat(leaves, dim=0).unsqueeze(0) for leaves in zip(*all_leaves, strict=True)]
    return ConcatenatedSamples(
        sample=cast(TSample, tree_unflatten(spec, concatenated)),
        cu_seqlens=row.cu_seqlens,
        max_seqlen=row.max_seqlen,
    )


class SampleConcatDataset(Dataset[SampleRow[TSample]], Stateful):
    """Dataset wrapper that serves rows of consecutive samples of its base dataset.

    Build it with ``from_item_lengths()``, which groups consecutive samples into rows of at most ``max_length``. A
    collator concatenates the samples of a row, e.g. ``concat_collate``.
    """

    def __init__(self, base_dataset: DatasetImplementingItemLengthProtocol[TSample], row_starts: torch.Tensor):
        """Constructs the ``SampleConcatDataset`` object.

        Args:
            base_dataset: The underlying dataset.
            row_starts: The index of the first base sample of every row, followed by the number of base samples. Row
                ``i`` concatenates the base samples ``row_starts[i]`` to ``row_starts[i + 1] - 1``.
                Shape: ``(num_rows + 1,)``.
        """
        self._base_dataset = base_dataset
        # One tensor instead of Python lists: the DataLoader workers read it without copying its memory pages.
        self._row_starts = row_starts

    @classmethod
    def from_item_lengths(cls, base_dataset: Dataset[TSample], max_length: int) -> "SampleConcatDataset[TSample]":
        """Builds the dataset that concatenates consecutive samples into rows of at most ``max_length``.

        The rows keep the order of the base dataset. A row takes samples until the next sample does not fit. To
        shuffle or group the samples by length, wrap the base dataset, e.g. in ``BufferSortedDataset``.

        Args:
            base_dataset: The underlying dataset. It must implement ``DatasetImplementingItemLengthProtocol``, and its
                ``item_length()`` must return the exact length of a sample.
            max_length: The maximum length of a row.

        Returns:
            The dataset of the rows.

        Raises:
            ValueError: If ``base_dataset`` has no ``item_length()``, ``max_length`` is not positive, or a sample is
                empty or longer than ``max_length``.
        """
        if not isinstance(base_dataset, DatasetImplementingItemLengthProtocol):
            raise ValueError(
                f"SampleConcatDataset needs the item lengths, but the base dataset ({type(base_dataset).__name__}) "
                f"has no item_length(). Implement DatasetImplementingItemLengthProtocol in the dataset."
            )
        if max_length <= 0:
            raise ValueError(f"max_length ({max_length}) must be positive.")

        row_starts: list[int] = []
        row_length = 0
        for index in range(len(base_dataset)):
            length = base_dataset.item_length(index)
            if length <= 0:
                raise ValueError(f"The sample at index ({index}) has length ({length}), but it must be positive.")
            if length > max_length:
                raise ValueError(
                    f"The sample at index ({index}) has length ({length}) above max_length ({max_length})."
                )
            if not row_starts or row_length + length > max_length:
                row_starts.append(index)
                row_length = 0
            row_length += length
        row_starts.append(len(base_dataset))

        return cls(base_dataset=base_dataset, row_starts=torch.tensor(row_starts, dtype=torch.int64))

    def __getitem__(self, index: int) -> SampleRow[TSample]:
        base_indices = range(int(self._row_starts[index]), int(self._row_starts[index + 1]))
        lengths = [self._base_dataset.item_length(base_index) for base_index in base_indices]
        cu_seqlens = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
        return SampleRow(
            samples=[self._base_dataset[base_index] for base_index in base_indices],
            cu_seqlens=cu_seqlens,
            max_seqlen=max(lengths),
        )

    def __len__(self) -> int:
        return len(self._row_starts) - 1

    def state_dict(self) -> dict[str, Any]:
        # The rows follow from the base dataset, so only the base dataset has state.
        if isinstance(self._base_dataset, Stateful):
            return {"base_dataset": self._base_dataset.state_dict()}
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if isinstance(self._base_dataset, Stateful):
            self._base_dataset.load_state_dict(state_dict["base_dataset"])
