from collections.abc import Generator
from contextlib import contextmanager

from d9d.offload import Offloadable, OffloadContext, OnloadContext
from d9d.parallel.runtime import BoundParameters, ModuleBinding, ParameterRuntime

from .model_stage_factory import TrackedModules


class ParameterBinding(Offloadable):
    """The bound parameters of the model stages of a loop, which the parameter runtime holds while installed.

    A sleep releases the buffers of the runtime, and a wake binds it again.
    """

    def __init__(self, runtime: ParameterRuntime, tracked_modules: TrackedModules):
        """Constructs the ``ParameterBinding`` object.

        Args:
            runtime: The parameter runtime, with the model stages registered.
            tracked_modules: The model stages of this rank.
        """
        self._runtime = runtime
        self._tracked_modules = tracked_modules
        self._bound: BoundParameters | None = None
        self._installed = False
        self._offloaded = False

    def _bind(self):
        self._bound = self._runtime.bind()
        self._bound.zero_grad()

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
            ValueError: If the binding is not installed, or if it sleeps.
        """
        if self._bound is None:
            raise ValueError("The parameters are not bound. Install the ParameterBinding, and wake the job first.")
        return self._bound

    def stage_bindings(self) -> dict[int, ModuleBinding]:
        """Returns the binding of the module of each model stage, keyed by the global index of its stage.

        Raises:
            ValueError: If the binding is not installed, or if it sleeps.
        """
        bound = self.bound
        return {stage_index: bound.module(module) for stage_index, module in self._tracked_modules.modules.items()}

    def offload(self, ctx: OffloadContext) -> None:
        """Releases the buffers of the runtime.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the binding is already offloaded, or if it is not installed.
        """
        if self._offloaded:
            raise RuntimeError("ParameterBinding is already offloaded.")
        if not self._installed:
            raise RuntimeError("ParameterBinding must be installed before it can be offloaded.")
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
