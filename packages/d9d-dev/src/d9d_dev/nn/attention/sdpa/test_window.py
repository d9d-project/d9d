import pytest
import torch
from d9d.nn.attention.sdpa import AttentionWindow


@pytest.mark.local
@pytest.mark.parametrize(
    "window",
    [
        AttentionWindow(None, 0),
        AttentionWindow(None, None),
        AttentionWindow(3, 2),
        AttentionWindow(None, -4),
        AttentionWindow(6, -2),
    ],
)
@pytest.mark.parametrize("keys_behind", [0, 3, -2])
def test_shifted_window_sees_the_same_keys(window, keys_behind) -> None:
    distance = torch.arange(-12, 13)
    visible = torch.ones_like(distance, dtype=torch.bool)
    if window.left is not None:
        visible &= distance <= window.left
    if window.right is not None:
        visible &= distance >= -window.right

    assert torch.equal(window.sees(distance), visible)
    # The shifted window measures distances from the key that is keys_behind behind the query.
    assert torch.equal(window.shifted(keys_behind).sees(distance - keys_behind), visible)


@pytest.mark.local
def test_rejects_empty_window() -> None:
    with pytest.raises(ValueError, match="is empty"):
        AttentionWindow(2, -3)
