import dataclasses
from collections.abc import Iterable, Sequence
from enum import Enum, auto

from ..bucket import BucketGradients, ParameterHandle, PendingGradientBuffers, Reduction


@dataclasses.dataclass(slots=True)
class _Window:
    """The backward passes that write the gradients of a bucket at the moment.

    Attributes:
        writers: The number of such passes. The first one prepares the gradients, and the last one reduces them.
        final: Whether a final pass of the step is among them.
    """

    writers: int = 0
    final: bool = False


class _StepState(Enum):
    """What the backward passes did to the gradients since ``zero_grad()``.

    Attributes:
        ZEROED: No backward pass that writes gradients started.
        WRITTEN: Such a pass started, and none raised.
        BROKEN: Such a pass raised, so the gradients are partial.
    """

    ZEROED = auto()
    WRITTEN = auto()
    BROKEN = auto()


class SharedGradients:
    """The gradients of the trainable buckets of one bound module, which its running backward passes share.

    Passes that write the gradients of a bucket at the same time reduce them once, after the last of them.
    """

    def __init__(self, name: str, reductions: Sequence[Reduction], pending: PendingGradientBuffers):
        """Constructs the ``SharedGradients`` object.

        Args:
            name: The name of the module in errors.
            reductions: The reductions of the trainable buckets of the module.
            pending: The gradient buffers of the runtime that the reduce-scatter stream may still read.
        """
        self._name = name
        self._reductions = tuple(reductions)
        self._pending = pending
        self._reduction_of = {handle: reduction for reduction in self._reductions for handle in reduction.handles}
        self._windows = {reduction: _Window() for reduction in self._reductions}
        # The number of running backward passes that write gradients.
        self._writing = 0
        self._state = _StepState.ZEROED

    @property
    def written(self) -> bool:
        """Whether a backward pass that writes gradients started since ``zero_grad()``."""
        return self._state is not _StepState.ZEROED

    @property
    def buckets(self) -> list[BucketGradients]:
        """The gradients of the trainable buckets."""
        return [reduction.gradients for reduction in self._reductions]

    def require_not_broken(self):
        """Checks that no backward pass that writes gradients raised since ``zero_grad()``.

        Raises:
            ValueError: If such a pass raised, so the gradients are partial.
        """
        # A failed pass can leave no bucket open, e.g. if it raised in a region without a group, while another pass
        # reduced every bucket.
        if self._state is _StepState.BROKEN:
            raise ValueError(
                f"A backward pass of the module ({self._name}) raised, so its gradients are partial. Call zero_grad() "
                "and run the step again."
            )

    def begin_backward(self, writes: bool):
        """Marks the start of a backward pass.

        Args:
            writes: Whether the pass writes gradients.

        Raises:
            ValueError: If a pass that writes gradients raised since ``zero_grad()``.
        """
        # The gradients of a failed pass are partial, and the next pass would add to them.
        self.require_not_broken()
        if writes:
            self._writing += 1
            self._state = _StepState.WRITTEN

    def end_backward(self, writes: bool, failed: bool):
        """Marks the end of a backward pass.

        After the last running pass that writes gradients, it frees the pending gradient buffers of the runtime. They
        are freed after the reads of the reduce-scatter stream, so they do not stay through the forward passes that
        follow.

        Args:
            writes: Whether the pass writes gradients.
            failed: Whether a region of the pass raised.
        """
        if not writes:
            return
        self._writing -= 1
        if failed:
            self._state = _StepState.BROKEN
        if self._writing == 0:
            self._pending.free_all()

    def open_bucket(self, reduction: Reduction):
        """Lets a backward pass write the gradients of a bucket.

        The first such pass prepares the gradients.

        Args:
            reduction: The reduction of the bucket.
        """
        window = self._windows[reduction]
        if window.writers == 0:
            reduction.prepare()
        window.writers += 1

    def close_bucket(self, reduction: Reduction, final: bool):
        """Marks the end of the writes of a backward pass to the gradients of a bucket.

        The last such pass reduces the gradients, and sums them across replicas if a final pass was among them.

        Args:
            reduction: The reduction of the bucket.
            final: Whether the pass is the final one of the step.
        """
        window = self._windows[reduction]
        window.final = window.final or final
        window.writers -= 1
        if window.writers == 0:
            final, window.final = window.final, False
            reduction.reduce(final)

    def require_no_stray(self, handles: Iterable[ParameterHandle] | None = None):
        """Checks that no backward pass wrote a gradient outside the regions of a pass that writes gradients.

        Args:
            handles: The parameters to check, or ``None`` for every parameter.

        Raises:
            ValueError: If an unsharded parameter has a gradient.
        """
        # The reductions point the unsharded gradients at their buffers only while a pass writes them, so a gradient of
        # a bucket that a pass writes cannot be told apart.
        checked = self._reduction_of if handles is None else handles
        written = [
            handle.plan.name for handle in checked if handle.unsharded.grad is not None and not self._is_open(handle)
        ]
        if written:
            raise ValueError(
                f"A backward pass of the module ({self._name}) wrote the gradients of the parameters ({written}) "
                "outside the regions of a pass that writes gradients, e.g. in a pass of start_backward_input(). "
                "Compute only input gradients there, e.g. with torch.autograd.grad(), and call zero_grad()."
            )

    def _is_open(self, handle: ParameterHandle) -> bool:
        reduction = self._reduction_of.get(handle)
        return reduction is not None and self._windows[reduction].writers > 0

    def zero_grad(self):
        """Zeroes the gradients, also the partial ones of a failed backward pass."""
        for reduction in self._reductions:
            reduction.zero_grad()
        for window in self._windows.values():
            window.writers, window.final = 0, False
        self._writing = 0
        self._state = _StepState.ZEROED

    def close(self):
        """Frees the gradients and sets the gradients of the sharded parameters to ``None``."""
        for reduction in self._reductions:
            reduction.close()
