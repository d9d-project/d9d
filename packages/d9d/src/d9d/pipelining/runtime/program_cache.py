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
        program_this_rank: The action sequence this rank executes. The last action of each stage that writes weight
            gradients has ``final`` set.
        has_backward: Whether the program contains backward work (derived from the composed actions).
    """

    program_this_rank: list[ActionBase]
    has_backward: bool


def _mark_final(program: list[ActionBase]) -> list[ActionBase]:
    # The executor runs the actions of a rank in order, also the sub-actions of a ComposeAction. So the last action of a
    # stage that writes weight gradients runs its last backward pass. The walk goes backwards and marks the first such
    # action of each stage that it meets.
    marked: set[int] = set()

    def mark(action: ActionBase) -> ActionBase:
        match action:
            case ComposeAction(actions=actions):
                return ComposeAction(tuple(reversed([mark(sub) for sub in reversed(actions)])))
            case BackwardFullInputComputeAction(full_backward=True) | BackwardWeightComputeAction() if (
                action.stage_idx not in marked
            ):
                marked.add(action.stage_idx)
                return dataclasses.replace(action, final=True)
            case _:
                return action

    return list(reversed([mark(action) for action in reversed(program)]))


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
            The cached program for this rank, with the last action of each stage that writes weight gradients marked
            as ``final``, and whether it contains backward work.
        """
        cache_value = self._cache.get(num_microbatches)
        if cache_value is None:
            program_all_ranks = self._builder.compose(num_microbatches=num_microbatches, pp_size=self._pp_size)
            has_backward = any(
                any(action.has_backward_work for action in sub_program) for sub_program in program_all_ranks.values()
            )
            cache_value = CachedPipelineProgram(
                program_this_rank=_mark_final(program_all_ranks[self._pp_rank]), has_backward=has_backward
            )
            self._cache[num_microbatches] = cache_value

        return cache_value
