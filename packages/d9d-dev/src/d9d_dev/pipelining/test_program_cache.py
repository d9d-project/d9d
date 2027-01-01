import pytest
from d9d.pipelining.factory import (
    PipelineSchedule1F1BConfig,
    PipelineScheduleDualPipeVConfig,
    PipelineScheduleGPipeConfig,
    PipelineScheduleZeroBubbleVConfig,
    build_program_builder,
)
from d9d.pipelining.program.builder import PipelineProgramBuilder, ScheduleStyle
from d9d.pipelining.runtime.action import (
    BackwardFullInputComputeAction,
    BackwardWeightComputeAction,
    ComposeAction,
    ForwardComputeAction,
)
from d9d.pipelining.runtime.program_cache import PipelineProgramCache


class _Group:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _OverlapBuilder(PipelineProgramBuilder):
    """Overlaps the last backward pass with a forward pass, so the final action is inside a ComposeAction."""

    def compose(self, num_microbatches, pp_size):
        program = [
            ForwardComputeAction(0, 0),
            BackwardFullInputComputeAction(0, 0, full_backward=True),
            ComposeAction((ForwardComputeAction(0, 1), BackwardFullInputComputeAction(0, 1, full_backward=True))),
        ]
        return dict.fromkeys(range(pp_size), program)

    @property
    def num_stages_per_rank(self):
        return 1

    @property
    def topology_style(self):
        return ScheduleStyle.loop

    @property
    def has_backward(self):
        return True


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
    "builder",
    [
        build_program_builder(PipelineScheduleGPipeConfig()),
        build_program_builder(PipelineSchedule1F1BConfig(num_stages_per_rank=2, zero_bubble=True)),
        build_program_builder(PipelineScheduleZeroBubbleVConfig()),
        build_program_builder(PipelineScheduleDualPipeVConfig()),
        _OverlapBuilder(),
    ],
    ids=["gpipe", "zero_bubble_1f1b", "zero_bubble_v", "dualpipe_v", "overlap"],
)
@pytest.mark.parametrize("rank", [0, 3])
def test_final_action_is_the_last_weight_action_of_each_stage(builder, rank):
    program = PipelineProgramCache(_Group(rank, 4), builder).program_for(8)
    # The marking keeps the actions and their order. The string of an action leaves out final.
    assert list(map(str, program.program_this_rank)) == list(map(str, builder.compose(8, 4)[rank]))
    actions = list(_flatten(program.program_this_rank))
    writers = [action for action in actions if _writes_weights(action)]

    # Exactly the last weight action of each stage is final.
    last = {action.stage_idx: action for action in writers}
    assert {action for action in writers if action.final} == set(last.values())
