import sys

import pytest
from d9d.nn.moe.layer import MoELayer

from d9d_dev.nn.moe.deepep import deepep_num_sms


@pytest.mark.local
def test_deepep_not_imported_on_init():
    MoELayer(
        hidden_dim=128,
        intermediate_dim_grouped=256,
        num_grouped_experts=4,
        top_k=2,
        router_renormalize_probabilities=True,
    )

    assert "deep_ep_cpp" not in sys.modules


@pytest.mark.local
@pytest.mark.parametrize(
    ("sm_counts", "ranks_per_gpu", "expected"),
    [
        ([132], 8, 14),
        ([108], 8, 12),
        ([58], 8, 6),
        ([132, 132], 4, 20),
        ([132, 58], 4, 12),
        ([24], 8, 2),
    ],
)
def test_deepep_num_sms(sm_counts, ranks_per_gpu, expected):
    assert deepep_num_sms(sm_counts, ranks_per_gpu, default=20) == expected


@pytest.mark.local
def test_deepep_too_few_sms():
    with pytest.raises(ValueError, match="at least 2 SMs"):
        deepep_num_sms([16], 8, default=20)
