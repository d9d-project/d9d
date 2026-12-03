import dataclasses
from collections.abc import Sequence
from typing import Any, Generic, TypeVar, cast

import torch
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import Dataset

from d9d.pytree import TensorTree, tree_flatten, tree_leaves, tree_map_only, tree_unflatten

from .buffer_sorted import DatasetImplementingItemLengthProtocol

TSample = TypeVar("TSample", bound=TensorTree)


@dataclasses.dataclass
class ConcatenatedSamples(Generic[TSample]):
    """A row that concatenates several samples, with the boundaries of the samples.

    Attributes:
        sample: The samples concatenated along dim 0. It has the structure of one sample.
        cu_seqlens: The start of each sample followed by the length of the row, in ``torch.int32``.
            Shape: ``(num_samples + 1,)``.
        max_seqlen: The length of the longest sample.
    """

    sample: TSample
    cu_seqlens: torch.Tensor
    max_seqlen: int


def _sample_length(sample: TensorTree) -> int:
    leaves = cast(list[torch.Tensor], tree_leaves(sample))
    if any(leaf.ndim == 0 for leaf in leaves):
        raise ValueError(
            "Every tensor of a sample must have the sample length as its first dimension, but a tensor has 0 "
            "dimensions. Store a per-sample value, e.g. a label, as a tensor with one value per token."
        )
    lengths = {leaf.shape[0] for leaf in leaves}
    if len(lengths) == 0:
        raise ValueError("A sample must contain at least one tensor.")
    if len(lengths) > 1:
        raise ValueError(f"All tensors of a sample must have the same length, but the lengths are ({lengths}).")
    return lengths.pop()


def concat_samples(samples: Sequence[TSample]) -> ConcatenatedSamples[TSample]:
    """Concatenates samples into one row.

    Every tensor of a sample has the sample length as its first dimension. A tensor that restarts in every sample,
    such as ``position_ids``, restarts at every sample of the row.

    Args:
        samples: The samples to concatenate. They must have the same structure.

    Returns:
        The concatenated samples and their boundaries.

    Raises:
        ValueError: If ``samples`` is empty, the samples have different structures, a sample has no tensors, or the
            tensors of a sample have no first dimension or different lengths.
    """
    if len(samples) == 0:
        raise ValueError("Pass at least one sample to concat_samples().")

    lengths = [_sample_length(sample) for sample in samples]

    leaves, spec = tree_flatten(samples[0])
    all_leaves = [leaves]
    for sample in samples[1:]:
        sample_leaves, sample_spec = tree_flatten(sample)
        if sample_spec != spec:
            raise ValueError(f"All samples must have the same structure, but got ({sample_spec}) and ({spec}).")
        all_leaves.append(sample_leaves)

    concatenated = [torch.cat(leaves, dim=0) for leaves in zip(*all_leaves, strict=True)]

    cu_seqlens = torch.zeros(len(samples) + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)

    return ConcatenatedSamples(
        sample=cast(TSample, tree_unflatten(spec, concatenated)),
        cu_seqlens=cu_seqlens,
        max_seqlen=max(lengths),
    )


def concat_collate(rows: Sequence[ConcatenatedSamples[TSample]]) -> ConcatenatedSamples[TSample]:
    """Collates one concatenated row into a microbatch.

    Use it with a microbatch size of 1: the row is the microbatch. Every tensor of the row gets a batch dimension
    of size 1.

    Args:
        rows: The rows of the microbatch.

    Returns:
        The row with a batch dimension.

    Raises:
        ValueError: If ``rows`` does not contain exactly one row.
    """
    if len(rows) != 1:
        raise ValueError(
            f"A microbatch must contain one concatenated row, but got ({len(rows)}). Set the microbatch size to 1."
        )

    row = rows[0]
    return ConcatenatedSamples(
        sample=tree_map_only(torch.Tensor, lambda leaf: leaf.unsqueeze(0), row.sample),
        cu_seqlens=row.cu_seqlens,
        max_seqlen=row.max_seqlen,
    )


class SampleConcatDataset(Dataset[ConcatenatedSamples[TSample]], Stateful):
    """Dataset wrapper that serves rows of concatenated samples of its base dataset.

    Build it with ``from_item_lengths()``, which groups consecutive samples into rows of at most ``max_length``.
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

    def __getitem__(self, index: int) -> ConcatenatedSamples[TSample]:
        start, end = int(self._row_starts[index]), int(self._row_starts[index + 1])
        return concat_samples([self._base_dataset[base_index] for base_index in range(start, end)])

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
