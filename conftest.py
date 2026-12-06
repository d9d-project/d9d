# The fixtures that the tests of every package share. Pytest loads this file for every test below the repository root.
import pytest
import torch


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(123)
