from collections.abc import Callable
from enum import StrEnum

from torch import nn

from .bound_module import BoundModule, RegionPlan
from .group import BoundGroup


class BackwardKind(StrEnum):
    """The kind of a backward pass of a module.

    Attributes:
        inputs: A pass that writes no weight gradients, e.g. the input pass of a split backward pass. It reduces
            nothing.
        intermediate: A pass that writes weight gradients and is not the last one of the step.
        final: The last pass of the step that writes weight gradients. It also sums the gradients across replicas.
    """

    inputs = "inputs"
    intermediate = "intermediate"
    final = "final"


class Region:
    """A region that a pass entered: its modules hold the unsharded weights of its group until ``exit()``."""

    def __init__(self, on_exit: Callable[[BaseException | None], None], group: BoundGroup | None):
        """Constructs the ``Region`` object.

        Args:
            on_exit: The work of the pass after the region, which gets the error of the region or ``None``.
            group: The group of the region, or ``None`` for a region without a group.
        """
        self._on_exit = on_exit
        self._parameters = () if group is None else tuple(handle.unsharded for handle in group.handles)
        self._open = True

    @property
    def parameters(self) -> tuple[nn.Parameter, ...]:
        """The unsharded parameters of the group of the region, which its modules hold until ``exit()``."""
        return self._parameters

    def exit(self, error: BaseException | None = None):
        """Leaves the region. Call it also when the code of the region raises.

        Args:
            error: The error that the code of the region raised, or ``None``. A region with an error ends its pass.

        Raises:
            ValueError: If the region already exited, if the bound parameters are closed, or if the work of a backward
                pass after the region fails, e.g. because autograd replaced a gradient instead of accumulating it.
        """
        if not self._open:
            raise ValueError("The region already exited. Call exit() once per region.")
        self._open = False
        self._on_exit(error)


class ForwardPass:
    """One forward pass of a module, region by region, until ``finish()``.

    The first forward pass after ``bind()`` records the order of its regions. A later pass must follow that order, and
    it prefetches the weights of the next region. Passes of one module can run at the same time, e.g. two microbatches
    whose regions alternate.
    """

    def __init__(self, bound: BoundModule):
        """Constructs the ``ForwardPass`` object.

        Args:
            bound: The bound module.

        Raises:
            ValueError: If the bound parameters are closed.
        """
        self._bound = bound
        # The regions of the recorded order, or None for a pass that records it. Read at the first region, so that a
        # pass created before another one recorded the order still prefetches.
        self._recorded: tuple[RegionPlan, ...] | None = None
        # The group of each region that the pass entered.
        self._order: list[BoundGroup | None] = []
        bound.require_open()
        self._state = bound.weights.begin_pass()
        self._failed = False

    def enter(self, root: nn.Module | None) -> Region:
        """Enters the next region of the pass with the unsharded weights of its group.

        Args:
            root: The root of the group of the region, or ``None`` for a region without a group.

        Returns:
            The region, open until its ``exit()``.

        Raises:
            ValueError: If the bound parameters are closed, if the pass ended, if its previous region is still open,
                if ``root`` is not the root of a group, or if the region differs from the recorded order.
        """
        self._bound.require_open()
        self._bound.weights.require_running(self._state)
        group = None if root is None else self._bound.group(root)
        index = len(self._order)
        if index == 0:
            self._recorded = self._bound.regions
        next_group = None
        if self._recorded is not None:
            if index >= len(self._recorded) or self._recorded[index].group is not group:
                raise ValueError(
                    f"The forward pass of the module ({self._bound.name}) enters the group "
                    f"({self._bound.describe([group])[0]}) at the region ({index}), but the recorded order is "
                    f"({self._bound.describe([region.group for region in self._recorded])}). Use the same order for "
                    "every microbatch and rank."
                )
            next_group = self._recorded[index + 1].group if index + 1 < len(self._recorded) else None
        try:
            self._bound.weights.enter(self._state, group, next_group)
        except BaseException:
            self._fail()
            raise
        self._order.append(group)
        return Region(lambda error: self._exit(group, error), group)

    def _exit(self, group: BoundGroup | None, error: BaseException | None):
        # After close(), the modules belong to the next bind.
        self._bound.require_open()
        self._bound.weights.exit(self._state, group)
        if error is not None:
            self._fail()

    def _fail(self):
        self._failed = True
        self._bound.weights.end_pass(self._state)

    def finish(self, error: BaseException | None = None):
        """Ends the pass, and records its order on the first pass.

        Args:
            error: The error that ended the pass, or ``None``. A pass with an error records nothing. After a region
                of the pass raised, pass its error.

        Raises:
            ValueError: If the bound parameters are closed, if a region of the pass raised and ``error`` is ``None``,
                if the pass already finished, if its last region is still open, if the first pass omits parameters,
                or if the pass differs from the recorded order.
        """
        if self._failed:
            # Without the error, the caller could believe that the pass recorded the order.
            if error is None:
                raise ValueError(
                    f"A region of this forward pass of the module ({self._bound.name}) raised. Pass its error to "
                    "finish(), and start a new pass."
                )
            return
        self._bound.require_open()
        self._bound.weights.require_running(self._state)
        self._bound.weights.end_pass(self._state)
        if error is not None:
            self._failed = True
            return

        # Passes that started before the order existed record it or compare with it as a whole.
        recorded = self._bound.regions
        if recorded is None:
            self._bound.record(self._order)
        elif len(self._order) != len(recorded) or any(
            group is not region.group for group, region in zip(self._order, recorded, strict=False)
        ):
            raise ValueError(
                f"The forward pass of the module ({self._bound.name}) ran the regions "
                f"({self._bound.describe(self._order)}), but the recorded order is "
                f"({self._bound.describe([region.group for region in recorded])}). Use the same order for every "
                "microbatch and rank."
            )


class BackwardPass:
    """One backward pass of a module, region by region in reverse order of the forward pass.

    The pass runs from its first region until its last one, until a region raises or until ``zero_grad()``. Passes of
    one module can run at the same time, e.g. with forward passes. Passes that write the gradients of a bucket at the
    same time reduce them once, after the last of them.
    """

    def __init__(self, bound: BoundModule, kind: BackwardKind):
        """Constructs the ``BackwardPass`` object.

        Args:
            bound: The bound module.
            kind: The kind of the pass.

        Raises:
            ValueError: If the bound parameters are closed, or if no forward pass recorded the order.
        """
        bound.require_open()
        regions = bound.regions
        if regions is None:
            raise ValueError(
                f"The module ({bound.name}) has no recorded order. Run a forward pass and call its finish() first."
            )
        self._bound = bound
        self._regions = regions
        self._kind = kind
        self._writes = kind is not BackwardKind.inputs
        self._state = bound.weights.begin_pass()
        # The regions run in reverse order, each once: a skipped region would leave a gradient buffer without memory,
        # and a region out of order would reduce gradients that are not complete yet.
        self._next_index = len(regions) - 1
        self._started = False
        self._failed = False

    def enter(self) -> Region:
        """Enters the next region in reverse order with its weights, and prepares the gradients that it writes.

        Returns:
            The region, open until its ``exit()``. The exit reduces the gradients that the pass completed.

        Raises:
            ValueError: If the bound parameters are closed, if a region of this pass raised, if the pass already ran all
                its regions, if the pass ended, if its previous region is still open, if a pass that writes gradients
                raised since ``zero_grad()``, if the final pass of the step already reduced a bucket of the region, if
                a gradient buffer of the region belongs to another stream than the current one, or if a parameter got
                a gradient outside the regions of a pass that writes gradients.
        """
        if self._failed:
            raise ValueError(
                f"A region of this backward pass of the module ({self._bound.name}) raised. Call zero_grad() and "
                "start a new pass with start_backward()."
            )
        if self._next_index < 0:
            raise ValueError(
                f"The backward pass of the module ({self._bound.name}) already ran all its regions. Start the next "
                "pass with start_backward()."
            )
        self._bound.require_open()
        self._bound.weights.require_running(self._state)
        index = self._next_index
        try:
            self._enter(index)
        except BaseException:
            self._fail()
            raise
        return Region(lambda error: self._exit(index, error), self._regions[index].group)

    def _enter(self, index: int):
        region = self._regions[index]
        if not self._started:
            self._bound.gradients.begin_backward(self._writes)
            self._started = True
        if self._writes:
            for reduction in region.to_prepare:
                self._bound.gradients.open_bucket(reduction)
        self._bound.weights.enter(self._state, region.group, self._regions[index - 1].group if index > 0 else None)

    def _exit(self, index: int, error: BaseException | None):
        # After close(), the modules and the gradient buffers belong to the next bind.
        self._bound.require_open()
        region = self._regions[index]
        self._bound.weights.exit(self._state, region.group)
        if error is not None:
            # A failed region leaves partial gradients, which no later region may build on.
            self._fail()
            return
        self._next_index -= 1
        try:
            if self._writes:
                for reduction in region.to_reduce:
                    self._bound.gradients.close_bucket(reduction, self._kind is BackwardKind.final)
            elif region.group is not None:
                self._bound.gradients.require_no_stray(region.group.handles)
        except BaseException:
            self._fail()
            raise
        if self._next_index < 0:
            self._bound.weights.end_pass(self._state)
            self._bound.gradients.end_backward(self._writes, failed=False)

    def _fail(self):
        self._failed = True
        self._bound.weights.end_pass(self._state)
        if self._started:
            self._bound.gradients.end_backward(self._writes, failed=True)
