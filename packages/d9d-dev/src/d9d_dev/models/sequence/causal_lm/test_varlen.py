import pytest
import torch
from d9d.models.io import SequenceHeadShared, SequenceInput, SequenceShared
from d9d.nn.attention import VarlenMetadata
from d9d.nn.head import SequenceCausalLMHeadShared
from d9d.pipelining.api import PipelineStageInfo

from d9d_dev.models.sequence.causal_lm.catalogue import D9D_MODEL_FACTORIES_CAUSAL_LM
from d9d_dev.nn.helper.tolerances import forward_tolerance_for

_VOCAB_SIZE = 90
_SEGMENT_LENGTHS = [7, 12, 14]


def _cross_entropy(
    model, input_ids: torch.Tensor, position_ids: torch.Tensor, varlen: VarlenMetadata | None
) -> torch.Tensor:
    output = model(
        SequenceInput(input_ids=input_ids),
        SequenceHeadShared(
            sequence=SequenceShared(position_ids=position_ids, varlen=varlen),
            head=SequenceCausalLMHeadShared(labels=input_ids),
        ),
    )
    return output.cross_entropy


@pytest.mark.local
@pytest.mark.parametrize(
    "model_factory_d9d",
    [factory for factories in D9D_MODEL_FACTORIES_CAUSAL_LM.values() for factory in factories],
)
def test_varlen_matches_separate_samples(model_factory_d9d, monkeypatch):
    # The varlen paths of the other backends have their own tests. Eager in fp32 runs on any GPU.
    monkeypatch.setenv("D9D_BACKEND_AUTO_SDPA", '{"kind": "eager"}')
    model = model_factory_d9d(PipelineStageInfo(current_stage=0, num_stages=1)).float()

    samples = [torch.randint(0, _VOCAB_SIZE, (1, length), device="cuda") for length in _SEGMENT_LENGTHS]
    positions = [torch.arange(length, device="cuda").unsqueeze(0) for length in _SEGMENT_LENGTHS]
    cu_seqlens = torch.tensor([0, *_SEGMENT_LENGTHS], device="cuda").cumsum(0).to(torch.int32)
    varlen = VarlenMetadata(cu_seqlens=cu_seqlens, max_seqlen=max(_SEGMENT_LENGTHS))

    concatenated = _cross_entropy(model, torch.cat(samples, dim=1), torch.cat(positions, dim=1), varlen)
    separate = torch.cat(
        [_cross_entropy(model, sample, position, None) for sample, position in zip(samples, positions, strict=True)],
        dim=1,
    )

    tolerance = forward_tolerance_for(torch.float32)
    torch.testing.assert_close(concatenated, separate, atol=tolerance.atol, rtol=tolerance.rtol)
