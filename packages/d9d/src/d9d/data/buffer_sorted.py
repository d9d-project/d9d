import random
from typing import Any, Protocol, TypeVar, runtime_checkable

from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import Dataset

_T_co = TypeVar("_T_co", covariant=True)


@runtime_checkable
class DatasetImplementingItemLengthProtocol(Protocol[_T_co]):
    """Protocol for datasets that return the length of an item without loading it.

    The length is the size of the item along its sequence dimension, e.g. the number of tokens, audio frames or
    image patches.
    """

    def __len__(self) -> int:
        """Returns the total number of items in the dataset."""
        ...

    def item_length(self, index: int) -> int:
        """Returns the length of the item at the given index.

        Args:
            index: The index of the item.

        Returns:
            The length of the item along its sequence dimension.
        """
        ...

    def __getitem__(self, item: int) -> _T_co:
        """Returns the item at the given index."""
        ...


class BufferSortedDataset(Dataset[_T_co], Stateful):
    """Dataset wrapper that serves items sorted by length within buffers, with local shuffling.

    Items of similar length end up in the same pack, which reduces padding in variable-length training.
    The shuffling keeps enough randomness in the order of updates. The wrapper implements
    ``DatasetImplementingItemLengthProtocol`` itself, so other wrappers can stack on it.

    Algorithm:

    1.  Select a range of ``buffer_size`` indices.
    2.  Build sort keys: ``(base_dataset.item_length(index), random_tie_breaker)``.
    3.  Sort the indices by these keys.
    4.  Split the sorted list into packs of ``pack_size`` items.
    5.  Shuffle the order of the packs.
    6.  Shuffle the items within each pack.
    7.  Flatten and serve.
    """

    def __init__(
        self,
        base_dataset: DatasetImplementingItemLengthProtocol[_T_co],
        buffer_size: int,
        pack_size: int,
        seed: int = 0,
    ):
        """Constructs the ``BufferSortedDataset`` object.

        Args:
            base_dataset: The underlying dataset.
            buffer_size: The number of items sorted together.
            pack_size: The size of a group of similar items, usually the batch or microbatch size.
            seed: The seed of the shuffling. All copies of the dataset, e.g. on all ranks and in all workers, must
                use the same seed, so that they serve the same item at the same index.
        """
        self._base_dataset = base_dataset
        self._buffer_size = buffer_size
        self._pack_size = pack_size
        self._seed = seed

        self._buffer_indices: list[int] = []
        self._buffer_idx: int = -1

    def _update_buffer_idx(self, buffer_idx: int):
        select_start = buffer_idx * self._buffer_size
        select_end = (buffer_idx + 1) * self._buffer_size
        select_end = min(select_end, len(self._base_dataset))

        base_idx = list(range(select_start, select_end))

        # A generator per buffer, so that the order does not depend on the buffers read before.
        rng = random.Random(f"{self._seed}:{buffer_idx}")

        sort_keys = [
            # The random tie-breaker shuffles items with equal sort keys.
            (self._base_dataset.item_length(idx), rng.random())
            for idx in base_idx
        ]

        local_idx = list(range(len(base_idx)))
        local_idx.sort(key=lambda i: sort_keys[i])

        local_idx_packs = [local_idx[i : i + self._pack_size] for i in range(0, len(local_idx), self._pack_size)]

        rng.shuffle(local_idx_packs)

        for pack in local_idx_packs:
            rng.shuffle(pack)

        flat_local_idx = [y for x in local_idx_packs for y in x]

        self._buffer_indices = [base_idx[local_id] for local_id in flat_local_idx]
        self._buffer_idx = buffer_idx

    def _base_index(self, index: int) -> int:
        needs_buffer_idx = index // self._buffer_size
        if self._buffer_idx != needs_buffer_idx:
            self._update_buffer_idx(needs_buffer_idx)

        return self._buffer_indices[index % self._buffer_size]

    def __getitem__(self, index: int) -> _T_co:
        return self._base_dataset[self._base_index(index)]

    def item_length(self, index: int) -> int:
        """Returns the length of the item served at the given index.

        Args:
            index: The index of the item.

        Returns:
            The length of the item along its sequence dimension.
        """
        return self._base_dataset.item_length(self._base_index(index))

    def __len__(self) -> int:
        return len(self._base_dataset)

    def state_dict(self) -> dict[str, Any]:
        # The order of every buffer follows from the seed, so only the base dataset has state.
        if isinstance(self._base_dataset, Stateful):
            return {"base_dataset": self._base_dataset.state_dict()}
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if isinstance(self._base_dataset, Stateful):
            self._base_dataset.load_state_dict(state_dict["base_dataset"])
