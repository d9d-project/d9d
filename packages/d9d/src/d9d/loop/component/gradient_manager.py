from contextlib import contextmanager

import torch
from torch.profiler import record_function

from d9d.dist_context import METRIC_DOMAIN, DistributedContext, MetricDim
from d9d.metric.catalogue.aggregation import WeightedMeanMetric
from d9d.offload import Offloadable, OffloadContext, OnloadContext

from ..config import GradientManagerConfig, dtype_from_name
from .model_stage_factory import TrackedModules
from .parameter_binding import ParameterBinding


class GradientManager(Offloadable):
    """Lifecycle manager for gradients during the training loop.

    It sets the gradient dtype, finishes the gradients that the parameter runtime reduces across ranks, and
    divides them by the accumulated loss weight before the optimizer step.
    """

    def __init__(
        self,
        dist_context: DistributedContext,
        tracked_modules: TrackedModules,
        binding: ParameterBinding,
        config: GradientManagerConfig,
    ):
        """Constructs the ``GradientManager`` object.

        Args:
            dist_context: The distributed context.
            tracked_modules: The model stages whose gradients are managed.
            binding: The bound parameters, which hold the gradients.
            config: The gradient handling configuration.
        """
        self._dist_context = dist_context
        self._tracked_modules = tracked_modules
        self._binding = binding
        self._config = config
        self._loss = WeightedMeanMetric()
        self._loss.to("cuda")

        self._installed = False
        self._offloaded = False
        self._in_flight_count = 0

    def _setup_grad_dtype(self):
        if self._config.grad_dtype is None:
            return

        grad_dtype = dtype_from_name(self._config.grad_dtype)
        for mod in self._tracked_modules.modules.values():
            for param in mod.parameters():
                if param.requires_grad:
                    param.grad_dtype = grad_dtype

    @contextmanager
    def install(self):
        """Activates gradient handling while the context is open.

        It sets the gradient dtype, which the parameter runtime reads when it binds. So install it before the
        ``ParameterBinding``.
        """
        self._setup_grad_dtype()
        self._installed = True
        try:
            yield
        finally:
            self._installed = False

    def add_loss_with_weight(self, loss: torch.Tensor, loss_weight: torch.Tensor):
        """Accumulates a loss value and its corresponding weight into the internal metric.

        Args:
            loss: The computed loss scalar.
            loss_weight: The weight associated with this loss.
        """
        self._loss.update(loss, loss_weight)
        self._in_flight_count += 1

    def sync_and_scale(self):
        """Finalizes gradients to be ready for the optimizer step.

        This method performs the following operations:

        1.  Waits for the gradient reductions of the parameter runtime.
        2.  Synchronizes the accumulated loss/weights across the distributed context.
        3.  Scales the gradients by the inverse of the total accumulated weight to
            normalize them.
        """
        with record_function("Wait & Scale Gradients"):
            bound = self._binding.bound
            bound.wait()

            if self._dist_context.is_distributed:
                # The tensor-parallel ranks share their tokens, so their loss weights count once.
                self._loss.sync(self._dist_context.mesh_for(METRIC_DOMAIN)[MetricDim.PP_DP_CP].get_group())
            bound.scale_grads(1.0 / self._loss.accumulated_weight)

    def compute_global_loss(self) -> torch.Tensor:
        """Calculates the final weighted mean loss.

        Returns:
            The averaged loss scalar across all accumulation steps and ranks.
        """
        return self._loss.compute()

    def zero_grad(self):
        """Resets the internal state for the next training step.

        This clears the gradients of the parameter runtime and resets the loss metrics.
        """
        self._binding.bound.zero_grad()
        self._loss.reset()
        self._in_flight_count = 0

    @property
    def has_in_flight_gradients(self) -> bool:
        """Whether a gradient accumulation is in flight.

        It becomes ``True`` after ``add_loss_with_weight`` and ``False`` after ``zero_grad``. During an
        accumulation, partial gradients live in the buffers of the parameter runtime, so offloading would lose them.
        """
        return self._in_flight_count > 0

    def offload(self, ctx: OffloadContext) -> None:
        """Releases the GPU state of the gradient manager: the residual loss accumulator is reset.

        The ``ParameterBinding`` releases the gradient buffers.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the gradient state is already offloaded, or if the manager is not installed.
        """
        if self._offloaded:
            raise RuntimeError("GradientManager is already offloaded.")
        if not self._installed:
            raise RuntimeError("GradientManager must be installed before it can be offloaded.")

        self._loss.reset()
        self._offloaded = True

    def onload(self, ctx: OnloadContext) -> None:
        """Reallocates on the GPU the gradient state released by ``offload``.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the gradient state is not offloaded.
        """
        if not self._offloaded:
            raise RuntimeError("GradientManager is not offloaded.")

        self._offloaded = False

    def is_offloaded(self) -> bool:
        """Reports whether the gradient state is offloaded.

        Returns:
            ``True`` if the gradient state is offloaded, otherwise ``False``.
        """
        return self._offloaded
