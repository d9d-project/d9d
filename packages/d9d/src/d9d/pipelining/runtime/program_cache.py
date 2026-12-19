import dataclasses
from typing import TYPE_CHECKING

from torch.distributed import ProcessGroup

from .action import ActionBase, BackwardFullInputComputeAction, BackwardWeightComputeAction, ComposeAction

if TYPE_CHECKING:
    from d9d.pipelining.program.builder import PipelineProgramBuilder


@dataclasses.dataclass(frozen=True, slots=True)
class CachedPipelineProgram:
    """A composed pipeline program for one microbatch count.

    Attributes:
        program_this_rank: The action sequence this rank executes.
        has_backward: Whether the program contains backward work (derived from the composed actions).
        final_actions: The last action of each stage of this rank that writes weight gradients.
    """

    program_this_rank: list[ActionBase]
    has_backward: bool
    final_actions: frozenset[ActionBase]


def _leaves(actions: list[ActionBase]) -> list[ActionBase]:
    result = []
    for action in actions:
        if isinstance(action, ComposeAction):
            result.extend(_leaves(list(action.actions)))
        else:
            result.append(action)
    return result


def _final_actions(program: list[ActionBase]) -> frozenset[ActionBase]:
    # The actions of a rank run one after the other, so the last one of a stage that writes weight gradients ends
    # its last backward pass.
    last: dict[int, ActionBase] = {}
    for action in _leaves(program):
        match action:
            case BackwardFullInputComputeAction(full_backward=True) | BackwardWeightComputeAction():
                last[action.stage_idx] = action
            case _:
                pass
    return frozenset(last.values())


class PipelineProgramCache:
    """Cache of composed per-rank pipeline programs, keyed on the microbatch count.

    A program depends only on the microbatch count and the (fixed) pipeline topology, so each count is
    composed once and reused across steps.
    """

    def __init__(self, pp_group: ProcessGroup, builder: "PipelineProgramBuilder"):
        """Constructs the ``PipelineProgramCache`` object.

        Args:
            pp_group: The pipeline-parallel process group, used to find the position of this rank in it.
            builder: Builder that composes the all-rank action program for a microbatch count.
        """
        self._pp_size = pp_group.size()
        self._pp_rank = pp_group.rank()
        self._builder = builder
        self._cache: dict[int, CachedPipelineProgram] = {}

    def program_for(self, num_microbatches: int) -> CachedPipelineProgram:
        """Returns the cached program for a microbatch count, composing it on first request.

        Args:
            num_microbatches: The number of microbatches in the step.

        Returns:
            The cached program for this rank and whether it contains backward work.
        """
        cache_value = self._cache.get(num_microbatches)
        if cache_value is None:
            program_all_ranks = self._builder.compose(num_microbatches=num_microbatches, pp_size=self._pp_size)
            has_backward = any(
                any(action.has_backward_work for action in sub_program) for sub_program in program_all_ranks.values()
            )
            program_this_rank = program_all_ranks[self._pp_rank]
            cache_value = CachedPipelineProgram(
                program_this_rank=program_this_rank,
                has_backward=has_backward,
                final_actions=_final_actions(program_this_rank),
            )
            self._cache[num_microbatches] = cache_value

        return cache_value
