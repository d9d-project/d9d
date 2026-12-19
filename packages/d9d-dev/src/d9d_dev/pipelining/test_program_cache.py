import pytest
from d9d.pipelining.factory import (
    PipelineSchedule1F1BConfig,
    PipelineScheduleDualPipeVConfig,
    PipelineScheduleGPipeConfig,
    PipelineScheduleZeroBubbleVConfig,
    build_program_builder,
)
from d9d.pipelining.runtime.action import BackwardFullInputComputeAction, BackwardWeightComputeAction, ComposeAction
from d9d.pipelining.runtime.program_cache import PipelineProgramCache


class _Group:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def _flatten(actions):
    for action in actions:
        if isinstance(action, ComposeAction):
            yield from _flatten(action.actions)
        else:
            yield action


def _writes_weights(action) -> bool:
    return isinstance(action, BackwardWeightComputeAction) or (
        isinstance(action, BackwardFullInputComputeAction) and action.full_backward
    )


@pytest.mark.local
@pytest.mark.parametrize(
    "config",
    [
        PipelineScheduleGPipeConfig(),
        PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=True),
        PipelineScheduleZeroBubbleVConfig(),
        PipelineScheduleDualPipeVConfig(),
    ],
    ids=["gpipe", "zero_bubble_1f1b", "zero_bubble_v", "dualpipe_v"],
)
@pytest.mark.parametrize("rank", [0, 3])
def test_final_action_is_the_last_weight_action_of_each_stage(config, rank):
    program = PipelineProgramCache(_Group(rank, 4), build_program_builder(config)).program_for(8)
    actions = list(_flatten(program.program_this_rank))
    writers = [action for action in actions if _writes_weights(action)]
    stages = {action.stage_idx for action in writers}

    # One final action per stage, which writes weight gradients, and no weight action of its stage runs after it.
    assert {action.stage_idx for action in program.final_actions} == stages
    assert len(program.final_actions) == len(stages)
    for final in program.final_actions:
        later = writers[writers.index(final) + 1 :]
        assert all(action.stage_idx != final.stage_idx for action in later)
