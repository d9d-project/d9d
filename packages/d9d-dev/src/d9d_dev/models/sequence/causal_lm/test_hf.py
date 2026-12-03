import pytest
from d9d.models.io import SequenceHeadShared, SequenceInput, SequenceShared
from d9d.nn.attention import VarlenMetadata
from d9d.nn.head import SequenceCausalLMHeadShared
from d9d.pipelining.api import PipelineStageInfo
from torch.testing import assert_close

from d9d_dev.models.sequence.catalogue import ModelCatalogue
from d9d_dev.models.sequence.causal_lm.batch import build_causal_lm_batch
from d9d_dev.models.sequence.causal_lm.catalogue import (
    D9D_MODEL_FACTORIES_CAUSAL_LM,
    D9D_TO_HF_MAPPER_CAUSAL_LM,
    HF_MODEL_FACTORY_CAUSAL_LM,
    HF_TO_D9D_MAPPER_CAUSAL_LM,
)
from d9d_dev.nn.helper import assert_mapped_gradients_close, clone_module_weights


@pytest.mark.local
@pytest.mark.parametrize(
    ("model_type", "model_factory_d9d"),
    [
        pytest.param(
            model_type,
            model_factory,
        )
        for model_type, factories in D9D_MODEL_FACTORIES_CAUSAL_LM.items()
        for model_factory in factories
    ],
)
@pytest.mark.parametrize("varlen", [False, True])
def test_consistent_to_hf(model_type: ModelCatalogue, model_factory_d9d, varlen: bool):
    stage = PipelineStageInfo(current_stage=0, num_stages=1)
    batch = build_causal_lm_batch(varlen=varlen)
    input_ids, position_ids, labels = batch.sequence.input_ids, batch.sequence.position_ids, batch.labels
    varlen_d9d = None
    if batch.sequence.varlen is not None:
        # A varlen batch is one row. HF finds its segments from the restarts of the position ids.
        input_ids, position_ids, labels = input_ids[-1:], position_ids[-1:], labels[-1:]
        # The d9d model gets the row without its last token.
        cu_seqlens = batch.sequence.varlen.cu_seqlens.clone()
        cu_seqlens[-1] -= 1
        varlen_d9d = VarlenMetadata(cu_seqlens=cu_seqlens, max_seqlen=int(cu_seqlens.diff().max()))

    labels_shift = labels[:, 1:]

    model_hf = HF_MODEL_FACTORY_CAUSAL_LM[model_type]()

    outputs_hf = model_hf(input_ids=input_ids, position_ids=position_ids, labels=labels)
    outputs_hf.loss.backward()

    model_d9d = model_factory_d9d(stage)
    clone_module_weights(from_module=model_hf, to_module=model_d9d, map_with=HF_TO_D9D_MAPPER_CAUSAL_LM[model_type])

    outputs_d9d = model_d9d(
        SequenceInput(input_ids=input_ids[:, :-1]),
        SequenceHeadShared(
            sequence=SequenceShared(position_ids=position_ids[:, :-1], varlen=varlen_d9d),
            head=SequenceCausalLMHeadShared(labels=labels_shift),
        ),
    )
    loss_d9d = outputs_d9d.cross_entropy[labels_shift != -100].mean()
    loss_d9d.backward()

    assert_close(loss_d9d, outputs_hf.loss, atol=1e-4, rtol=0.001)
    assert_mapped_gradients_close(
        from_module=model_d9d, to_module=model_hf, map_with=D9D_TO_HF_MAPPER_CAUSAL_LM[model_type]
    )
