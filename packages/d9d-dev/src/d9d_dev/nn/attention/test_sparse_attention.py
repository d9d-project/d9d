from functools import partial

import pytest
import torch
from d9d.nn.attention import (
    CompressedSparseAttention,
    GroupedQuerySparseAttention,
    MiniMaxSparseAttention,
    MultiHeadLatentSparseAttention,
    QwenSparseAttention,
    SparseAttention,
    VarlenMetadata,
)
from d9d.nn.positional import RotaryEmbeddingStyle

_HALF = RotaryEmbeddingStyle.HALF

_LAYERS = {
    "dsa-gqa": partial(GroupedQuerySparseAttention, 32, 4, 2, 16, 2, 16, 4, None, _HALF, rope_dim=8),
    "dsa-mla": partial(MultiHeadLatentSparseAttention, 32, 4, 8, 8, 16, 16, None, 1e-6, 2, 16, 4, _HALF),
    "qsa": partial(QwenSparseAttention, 32, 4, 2, 16, _HALF, rope_dim=8, index_head_dim=16, token_budget=8),
    "msa": partial(
        MiniMaxSparseAttention, 32, 4, 2, 16, _HALF, rope_dim=8, index_head_dim=16, block_size=4, num_blocks=2
    ),
    "csa": partial(CompressedSparseAttention, 32, 4, 16, 16, 2, 8, compress_ratio=4, index_head_dim=16, index_top_k=2),
    "hca": partial(CompressedSparseAttention, 32, 4, 16, 16, 2, 8, compress_ratio=128),
}


@pytest.mark.local
@pytest.mark.parametrize("kind", _LAYERS)
def test_sparse_training_call(kind: str) -> None:
    torch.manual_seed(52)
    module = _LAYERS[kind]()
    module.reset_parameters()
    layer: SparseAttention = module
    x = torch.randn(1, 21, 32, requires_grad=True)
    rope = (x.new_ones(1, 21, 8), x.new_zeros(1, 21, 8))
    pack = VarlenMetadata(torch.tensor([0, 5, 21], dtype=torch.int32), 16)
    expected = layer(x, rope, pack)
    output, kl = layer(x, rope, pack, return_indexer_loss=True)
    torch.testing.assert_close(output, expected)
    assert output.shape == x.shape
    assert kl.shape == ()
    assert kl.device == x.device
    if kind == "hca":
        assert kl.item() == 0
    (dx,) = torch.autograd.grad(output.square().mean() + kl, x)
    assert dx.isfinite().all()
    assert dx.count_nonzero() > 0
