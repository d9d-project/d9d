import torch
from torch.profiler import record_function

from d9d.dist_context import METRIC_DOMAIN, DistributedContext, MetricDim
from d9d.metric.catalogue.aggregation import WeightedMeanMetric

from .parameter_binding import ParameterBinding


class GradientAccumulator:
    """The gradient accumulation of a training step over its microbatches.

    It accumulates the weighted loss of each microbatch. At the end of the step, it waits for the gradients that the
    parameter runtime reduces across ranks, and divides them by the total loss weight.
    """

    def __init__(self, dist_context: DistributedContext, parameter_binding: ParameterBinding):
        """Constructs the ``GradientAccumulator`` object.

        Args:
            dist_context: The distributed context.
            parameter_binding: The parameter binding, which holds the gradients.
        """
        self._dist_context = dist_context
        self._parameter_binding = parameter_binding
        self._loss = WeightedMeanMetric()
        self._loss.to("cuda")

    def add_loss_with_weight(self, loss: torch.Tensor, loss_weight: torch.Tensor):
        """Accumulates a loss value and its corresponding weight into the internal metric.

        Args:
            loss: The computed loss scalar.
            loss_weight: The weight associated with this loss.
        """
        self._loss.update(loss, loss_weight)

    def finish(self):
        """Finishes the gradients of the step for the optimizer step.

        It waits for the gradient reductions of the parameter runtime, sums the loss weights across the ranks and
        divides the gradients by the total.
        """
        with record_function("Wait & Scale Gradients"):
            bound = self._parameter_binding.bound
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
        self._parameter_binding.bound.zero_grad()
        self._loss.reset()
