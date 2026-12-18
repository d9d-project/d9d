import dataclasses
from collections.abc import Sequence

import torch

from .group import BoundGroup


@dataclasses.dataclass(eq=False, slots=True)
class PassState:
    """The weights that one forward or backward pass holds.

    Attributes:
        prefetched: The group whose weights the pass prefetched for its next region, or ``None``.
        inside: Whether a region of the pass is open.
        ended: Whether the pass ended, so that it holds nothing.
    """

    prefetched: BoundGroup | None = None
    inside: bool = False
    ended: bool = False


class SharedWeights:
    """The gathered weights and the unsharded parameters of one bound module, which its running passes share.

    A pass holds the weights of its open region and of its prefetched group. A gather runs only if the weights are not
    there yet, and they stay until the last holder releases them. The modules hold an unsharded parameter while an open
    region of any pass uses it.
    """

    def __init__(self, name: str, groups: Sequence[BoundGroup]):
        """Constructs the ``SharedWeights`` object.

        Args:
            name: The name of the module in errors.
            groups: The groups of the module.
        """
        self._name = name
        # Each item once, though a tied parameter or a shared bucket is in several groups.
        self._handles = tuple(dict.fromkeys(handle for group in groups for handle in group.handles))
        self._gathers = tuple(dict.fromkeys(gather for group in groups for gather in group.gathers))
        self._passes: set[PassState] = set()
        # The number of open regions of each parameter: its modules hold the unsharded parameter while it is not zero.
        self._inside = dict.fromkeys(self._handles, 0)
        self._open_regions = 0

    def begin_pass(self) -> PassState:
        """Starts a forward or a backward pass.

        Returns:
            The weights that the pass holds, none so far.
        """
        state = PassState()
        self._passes.add(state)
        return state

    def require_running(self, state: PassState):
        """Checks that a pass can enter its next region.

        Args:
            state: The pass.

        Raises:
            ValueError: If the pass ended, or if its previous region is still open.
        """
        if state.ended:
            raise ValueError(
                f"This pass of the module ({self._name}) ended: it finished, a region of it raised, or zero_grad() "
                "ended it. Start a new pass."
            )
        if state.inside:
            raise ValueError(
                f"The previous region of this pass of the module ({self._name}) is still open. Call exit() on it "
                "before the pass enters its next region."
            )

    def require_no_open_regions(self):
        """Checks that every region of every pass exited.

        Raises:
            ValueError: If a region is open.
        """
        if self._open_regions:
            raise ValueError(
                f"The module ({self._name}) has open regions ({self._open_regions}). Call exit() on every region, "
                "also when it raises."
            )

    def enter(self, state: PassState, group: BoundGroup | None, next_group: BoundGroup | None):
        """Opens a region of a pass: puts the unsharded weights of a group into its modules and prefetches the next one.

        The pass holds the weights of ``group`` until ``exit()`` and those of ``next_group`` until its next region.

        Args:
            state: The pass.
            group: The group of the region, or ``None`` for a region without a group.
            next_group: The group of the next region of the pass, or ``None``.
        """
        # A fresh event for every region: the sharded weights can change between regions, e.g. by an optimizer step
        # before an evaluation. In steady state, the gather stream already waits for the previous region, so the event
        # adds no wait.
        weights_written = torch.cuda.current_stream().record_event()
        previous = state.prefetched
        state.prefetched = None
        # The prefetch of the previous region already holds the weights of this one.
        if previous is not group:
            self._hold(group)
            self._release(previous)
        try:
            for gather in () if group is None else group.gathers:
                gather.start(weights_written)
                gather.wait()
            # The gathers of this region start first, so the prefetch does not delay them.
            self._hold(next_group)
            state.prefetched = next_group
            for gather in () if next_group is None else next_group.gathers:
                gather.start(weights_written)
        except BaseException:
            self._release(group)
            self._release(state.prefetched)
            state.prefetched = None
            raise

        for handle in () if group is None else group.handles:
            # A parameter that another open region uses is already in its modules.
            if self._inside[handle] == 0:
                handle.put_unsharded()
            self._inside[handle] += 1
        state.inside = True
        self._open_regions += 1

    def exit(self, state: PassState, group: BoundGroup | None):
        """Closes the region of a pass that ``enter()`` opened.

        It puts the sharded parameters back once no open region uses them, and frees the weights that no region and no
        prefetch holds.

        Args:
            state: The pass.
            group: The group of the region.
        """
        for handle in () if group is None else group.handles:
            self._inside[handle] -= 1
            if self._inside[handle] == 0:
                handle.put_sharded()
        self._release(group)
        state.inside = False
        self._open_regions -= 1

    def end_pass(self, state: PassState):
        """Ends a pass and frees the weights that only its prefetch holds.

        Args:
            state: The pass, without an open region.
        """
        if state.ended:
            return
        self._release(state.prefetched)
        state.prefetched = None
        state.ended = True
        self._passes.discard(state)

    def end_all(self):
        """Ends every pass.

        Raises:
            ValueError: If a region is open.
        """
        self.require_no_open_regions()
        for state in list(self._passes):
            self.end_pass(state)

    def _hold(self, group: BoundGroup | None):
        for gather in () if group is None else group.gathers:
            gather.hold()

    def _release(self, group: BoundGroup | None):
        for gather in () if group is None else group.gathers:
            gather.release()

    def free(self):
        """Frees the unsharded weights, so the next region gathers the sharded weights again."""
        for gather in self._gathers:
            gather.free()

    def close(self):
        """Ends every pass, and frees the weights and the unsharded parameters."""
        for state in self._passes:
            state.ended = True
        self._passes.clear()
        # A region that the caller did not exit, e.g. after an error, leaves the unsharded parameters in the modules.
        for handle, inside in self._inside.items():
            if inside:
                handle.put_sharded()
        for gather in self._gathers:
            gather.close()
        # The gathers release the parameters that view their weight buffers.
        for handle in self._handles:
            if handle.local:
                handle.release()
