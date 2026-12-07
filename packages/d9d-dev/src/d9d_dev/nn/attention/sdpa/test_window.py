import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow


@pytest.mark.local
@pytest.mark.parametrize(
    ("window", "visible"),
    # The keys at the distances from -4 (4 positions after the query) to 4 (4 positions before it).
    [
        (AttentionWindow(None, 0), [0, 0, 0, 0, 1, 1, 1, 1, 1]),
        (AttentionWindow(None, None), [1, 1, 1, 1, 1, 1, 1, 1, 1]),
        (AttentionWindow(3, 2), [0, 0, 1, 1, 1, 1, 1, 1, 0]),
        (AttentionWindow(None, -2), [0, 0, 0, 0, 0, 0, 1, 1, 1]),
        (AttentionWindow(3, -2), [0, 0, 0, 0, 0, 0, 1, 1, 0]),
        (AttentionWindow(-3, None), [1, 1, 0, 0, 0, 0, 0, 0, 0]),
    ],
)
@pytest.mark.parametrize("keys_behind", [0, 3, -2])
def test_shifted_window_sees_the_same_keys(window, visible, keys_behind) -> None:
    distance = torch.arange(-4, 5)
    visible = torch.tensor(visible, dtype=torch.bool)

    assert torch.equal(window.sees(distance), visible)
    # The shifted window measures distances from the key that is keys_behind behind the query.
    assert torch.equal(window.shifted(keys_behind).sees(distance - keys_behind), visible)


@pytest.mark.local
def test_rejects_empty_window() -> None:
    with pytest.raises(ValueError, match="is empty"):
        AttentionWindow(2, -3)
