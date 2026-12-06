import torch
from d9d.pipelining.api import ModuleSupportsPipelining, StageBoundary, TensorSpec
from d9d_autograd_dev.split_backward.definitions import SplitBackwardModel, Transfer


class PipelineModel(SplitBackwardModel, ModuleSupportsPipelining):
    def stage_transfer_spec(self, pipeline_input: Transfer, boundary: StageBoundary) -> Transfer:
        return Transfer(x=TensorSpec(shape=(pipeline_input.x.shape[0], 8), dtype=torch.float32))
