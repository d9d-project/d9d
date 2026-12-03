from typing import Any

import pytest
import torch
from d9d.data import BufferSortedDataset, SampleConcatDataset, SampleRow, concat_collate
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import TensorDataset


class _LengthDataset(Stateful):
    """Serves the item ``i`` as ``{"input_ids": [i] * lengths[i], "position_ids": arange(lengths[i])}``."""

    def __init__(self, lengths: list[int]):
        self.lengths = lengths
        self.loaded_state: dict[str, Any] | None = None

    def __len__(self) -> int:
        return len(self.lengths)

    def item_length(self, index: int) -> int:
        return self.lengths[index]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.full((self.lengths[index],), index),
            "position_ids": torch.arange(self.lengths[index]),
        }

    def state_dict(self) -> dict[str, Any]:
        return {"lengths": self.lengths}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.loaded_state = state_dict


def _row_items(row: SampleRow) -> list[int]:
    return [int(sample["input_ids"][0]) for sample in row.samples]


def _row(samples: list[dict[str, torch.Tensor]], lengths: list[int]) -> SampleRow:
    cu_seqlens = torch.tensor([0, *lengths]).cumsum(0).to(torch.int32)
    return SampleRow(samples=samples, cu_seqlens=cu_seqlens, max_seqlen=max(lengths))


@pytest.mark.local
def test_concat_collate():
    row = _row(
        [
            {"input_ids": torch.tensor([1, 2]), "nested": (torch.tensor([[1.0], [2.0]]),)},
            {"input_ids": torch.tensor([3, 4, 5]), "nested": (torch.tensor([[3.0], [4.0], [5.0]]),)},
        ],
        lengths=[2, 3],
    )

    batch = concat_collate([row])

    assert torch.equal(batch.sample["input_ids"], torch.tensor([[1, 2, 3, 4, 5]]))
    assert torch.equal(batch.sample["nested"][0], torch.tensor([[[1.0], [2.0], [3.0], [4.0], [5.0]]]))
    assert torch.equal(batch.cu_seqlens, row.cu_seqlens)
    assert batch.max_seqlen == 3


@pytest.mark.local
@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([], r"one concatenated row, but got \(0\)"),
        ([_row([{"a": torch.zeros(2)}], [2])] * 2, r"one concatenated row, but got \(2\)"),
        ([_row([{"a": torch.zeros(2)}, {"b": torch.zeros(2)}], [2, 2])], r"index \(1\) of the row has the structure"),
        ([_row([{"a": torch.zeros(2), "b": torch.zeros(3)}], [2])], r"sample length \(2\).*shape \(\(3,\)\)"),
        ([_row([{"a": torch.zeros(2), "label": torch.tensor(1)}], [2])], r"shape \(\(\)\)"),
    ],
)
def test_concat_collate_rejects(rows, match):
    with pytest.raises(ValueError, match=match):
        concat_collate(rows)


@pytest.mark.local
@pytest.mark.parametrize(
    ("lengths", "max_length", "expected_rows"),
    [
        ([3, 3, 2, 2, 2, 3], 6, [[0, 1], [2, 3, 4], [5]]),
        # Next-fit keeps the order and does not fill an earlier row with a later short item.
        ([4, 4, 1], 5, [[0], [1, 2]]),
        ([5, 5], 5, [[0], [1]]),
        ([1, 1, 1], 10, [[0, 1, 2]]),
        ([], 10, []),
    ],
)
def test_sample_concat_dataset(lengths, max_length, expected_rows):
    dataset = SampleConcatDataset.from_item_lengths(_LengthDataset(lengths), max_length=max_length)

    rows = [dataset[i] for i in range(len(dataset))]

    assert [_row_items(row) for row in rows] == expected_rows
    for row, items in zip(rows, expected_rows, strict=True):
        row_lengths = [lengths[item] for item in items]
        assert row.cu_seqlens.diff().tolist() == row_lengths
        assert row.cu_seqlens.dtype == torch.int32
        assert row.max_seqlen == max(row_lengths)


@pytest.mark.local
def test_sample_concat_dataset_keeps_order_of_wrapped_dataset():
    base = BufferSortedDataset(_LengthDataset([5, 1, 4, 2, 3, 6]), buffer_size=6, pack_size=1, seed=0)
    served = [base[i]["input_ids"][0].item() for i in range(len(base))]

    dataset = SampleConcatDataset.from_item_lengths(base, max_length=7)

    items = [item for i in range(len(dataset)) for item in _row_items(dataset[i])]
    assert items == served


@pytest.mark.local
@pytest.mark.parametrize(
    ("base_dataset", "max_length", "match"),
    [
        (_LengthDataset([1, 50, 1]), 10, r"index \(1\) has length \(50\)"),
        (_LengthDataset([1]), 0, r"max_length \(0\) must be positive"),
        (_LengthDataset([3, 0]), 10, r"index \(1\) has length \(0\), but it must be positive"),
        (TensorDataset(torch.zeros(4)), 10, r"base dataset \(TensorDataset\) has no item_length\(\)"),
    ],
)
def test_sample_concat_dataset_rejects(base_dataset, max_length, match):
    with pytest.raises(ValueError, match=match):
        SampleConcatDataset.from_item_lengths(base_dataset, max_length=max_length)


@pytest.mark.local
def test_sample_concat_dataset_state_is_state_of_base():
    base = _LengthDataset([1, 2])
    dataset = SampleConcatDataset.from_item_lengths(base, max_length=4)

    state = dataset.state_dict()
    dataset.load_state_dict(state)

    assert state == {"base_dataset": {"lengths": [1, 2]}}
    assert base.loaded_state == {"lengths": [1, 2]}
