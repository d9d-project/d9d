from collections.abc import Generator
from contextlib import contextmanager

from d9d.offload import Offloadable, OffloadContext, OnloadContext
from d9d.parallel.runtime import BoundParameters, ParameterRuntime


class ParameterBinding(Offloadable):
    """The component that holds the bound parameters of the model stages of a loop while it is installed.

    A sleep releases the buffers of the runtime, and a wake binds it again.
    """

    def __init__(self, runtime: ParameterRuntime):
        """Constructs the ``ParameterBinding`` object.

        Args:
            runtime: The parameter runtime, with the model stages registered.
        """
        self._runtime = runtime
        self._bound: BoundParameters | None = None
        self._installed = False
        self._offloaded = False

    def _bind(self):
        self._bound = self._runtime.bind()

    def _close(self):
        if self._bound is not None:
            self._bound.close()
            self._bound = None

    @contextmanager
    def install(self) -> Generator[None, None, None]:
        """Binds the runtime while the context is open, except while offloaded."""
        # A binding that sleeps binds at its wake.
        if not self._offloaded:
            self._bind()
        self._installed = True
        try:
            yield
        finally:
            self._installed = False
            self._close()

    @property
    def bound(self) -> BoundParameters:
        """The bound parameters.

        Raises:
            RuntimeError: If the binding is not installed, or if it is offloaded.
        """
        if self._bound is None:
            raise RuntimeError("The parameters are not bound. Call install() first, and onload() after offload().")
        return self._bound

    def require_between_steps(self):
        """Checks that no step holds gradients, so that an offload loses none.

        Raises:
            RuntimeError: If a backward pass wrote gradients since the start of the step.
        """
        if self._bound is not None and self._bound.gradients_written:
            raise RuntimeError(
                "A step holds gradients, and an offload would lose them. Offload between steps, e.g. from an "
                "EVENT_TRAIN_STEP_POST handler."
            )

    def offload(self, ctx: OffloadContext) -> None:
        """Releases the buffers of the runtime.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the binding is already offloaded, if it is not installed, or if a step holds gradients.
        """
        if self._offloaded:
            raise RuntimeError("ParameterBinding is already offloaded.")
        if not self._installed:
            raise RuntimeError("ParameterBinding must be installed before it can be offloaded.")
        self.require_between_steps()
        self._close()
        self._offloaded = True

    def onload(self, ctx: OnloadContext) -> None:
        """Binds the runtime again, if the binding is installed.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the binding is not offloaded.
        """
        if not self._offloaded:
            raise RuntimeError("ParameterBinding is not offloaded.")
        if self._installed:
            self._bind()
        self._offloaded = False

    def is_offloaded(self) -> bool:
        """Reports whether the buffers of the runtime are released.

        Returns:
            ``True`` if the binding is offloaded, otherwise ``False``.
        """
        return self._offloaded
