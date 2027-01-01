import abc
import dataclasses
from collections.abc import Iterable, Sequence

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor

from d9d.parallel.placement import dist_grad_from_local

from ..plan import GatheredBucketPlan, LocalBucketPlan, chunk_places, local_places, shard_places
from .buffer import ManagedBuffer
from .parameter import ParameterHandle
from .streams import SideStreams


@dataclasses.dataclass(frozen=True, slots=True)
class GradientView:
    """A parameter and a gradient of it that views flat gradients.

    Attributes:
        handle: The parameter.
        grad: The view, e.g. the gradient of its unsharded parameter in a gradient buffer.
    """

    handle: ParameterHandle
    grad: Tensor


def _attach_grads(views: Iterable[GradientView]):
    # The unsharded parameters view the gradients only while a backward pass may write them. A gradient buffer without
    # memory would turn a write at another time into an illegal memory access, so such a write creates a new tensor.
    for view in views:
        if view.handle.unsharded.grad is not None:
            raise ValueError(
                f"The parameter ({view.handle.plan.name}) got a gradient outside the regions of a backward pass that "
                "writes gradients, e.g. in a pass of start_backward_input(). Compute only input gradients there, "
                "e.g. with torch.autograd.grad(), and call zero_grad()."
            )
        view.handle.unsharded.grad = view.grad


def _detach_grads(views: Iterable[GradientView]):
    for view in views:
        view.handle.unsharded.grad = None


def _check_accumulated(views: Iterable[GradientView]):
    for view in views:
        if view.handle.unsharded.grad is not view.grad:
            raise ValueError(
                f"The gradient of the parameter ({view.handle.plan.name}) was replaced during the backward pass, e.g. "
                "by backward(create_graph=True). Call backward() without create_graph=True."
            )


class BucketGradients:
    """The flat gradients of a bucket on this rank, which the gradients of its sharded parameters view."""

    def __init__(
        self,
        tensor: Tensor,
        local_views: Sequence[GradientView],
        replica_process_groups: Sequence[ProcessGroup],
    ):
        """Constructs the ``BucketGradients`` object.

        It zeroes the flat gradients and points the gradients of the sharded parameters at them.

        Args:
            tensor: The flat gradients: the gradient shard of this rank in a gathered bucket, the full gradients
                otherwise.
            local_views: The local gradient of each parameter of the bucket, a view of ``tensor``.
            replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        """
        self._tensor = tensor
        self._replica_process_groups = replica_process_groups
        self._reduced = False
        # The gradient of each sharded parameter: a view of the flat gradients.
        self._views = [
            GradientView(handle=view.handle, grad=dist_grad_from_local(view.handle.plan.sharded.data, view.grad))
            if isinstance(view.handle.plan.sharded.data, DTensor)
            else view
            for view in local_views
        ]
        self.reset()

    @property
    def tensor(self) -> Tensor:
        """The flat gradients."""
        return self._tensor

    @property
    def reduced(self) -> bool:
        """Whether ``reduce_replicas()`` ran since ``reset()``."""
        return self._reduced

    def reset(self):
        """Zeroes the gradients and points the gradients of the sharded parameters at them again."""
        self._tensor.zero_()
        self._reduced = False
        for view in self._views:
            view.handle.plan.sharded.grad = view.grad

    def require_unreduced(self):
        """Checks that a backward pass may still write the gradients.

        Raises:
            ValueError: If the final backward pass of this step already reduced them.
        """
        # A pass after the final one would add unsummed gradients to the summed ones, or write a buffer that the sum
        # still reads.
        if self._reduced:
            names = [view.handle.plan.name for view in self._views]
            raise ValueError(
                f"The final backward pass of this step already reduced the gradients of the parameters ({names}). "
                "Pass final=True to start_backward() only for the last backward pass of the module in the step, and "
                "call zero_grad() before the next step."
            )

    def reduce_replicas(self):
        """Sums the gradients across replicas on the current stream."""
        for process_group in self._replica_process_groups:
            dist.all_reduce(self._tensor, op=dist.ReduceOp.SUM, group=process_group)
        self._reduced = True

    def check(self):
        """Checks that the gradient of every sharded parameter still views the flat gradients.

        Raises:
            ValueError: If a gradient was replaced since ``reset()``.
        """
        for view in self._views:
            if view.handle.plan.sharded.grad is not view.grad:
                raise ValueError(
                    f"The gradient of the parameter ({view.handle.plan.name}) was replaced, so the runtime can neither "
                    "scale nor clear it. Change the gradient in place."
                )

    @torch.no_grad()
    def run_hooks(self):
        """Runs the post-accumulate-grad hooks of the sharded parameters.

        A gradient that a hook replaces is copied back into the flat gradients.

        Raises:
            ValueError: If a hook set a gradient to ``None``.
        """
        for view in self._views:
            sharded = view.handle.plan.sharded
            view.handle.run_post_accumulate_hooks()

            # The hooks can replace the gradient, as PyTorch allows, so its value goes back into the bucket.
            current = sharded.grad
            if current is view.grad:
                continue
            if current is None:
                raise ValueError(
                    f"A hook set the gradient of the parameter ({view.handle.plan.name}) to None. Zero it in place, "
                    "e.g. with grad.zero_()."
                )
            view.grad.copy_(current)
            sharded.grad = view.grad

    def clear(self):
        """Sets the gradients of the sharded parameters to ``None`` and frees the flat gradients."""
        for view in self._views:
            view.handle.plan.sharded.grad = None
        self._tensor = self._tensor.new_empty(0)
        self._views = []


class Reduction(abc.ABC):
    """Abstract base class for the gradients of a trainable bucket and their reduction across ranks."""

    @property
    @abc.abstractmethod
    def gradients(self) -> BucketGradients:
        """The gradients that the sharded parameters view."""

    @property
    @abc.abstractmethod
    def handles(self) -> tuple[ParameterHandle, ...]:
        """The parameters of the bucket."""

    @abc.abstractmethod
    def prepare(self):
        """Points the unsharded gradients at the bucket for a backward pass, before its first region of the bucket.

        Raises:
            ValueError: If the final backward pass of the step already reduced the bucket, or if an unsharded
                parameter got a gradient outside the regions of a pass that writes gradients.
        """

    @abc.abstractmethod
    def reduce(self, final: bool):
        """Reduces the gradients of a backward pass after its last region of the bucket, and detaches them.

        Args:
            final: Whether this is the final backward pass of the step, which also sums the gradients across replicas.

        Raises:
            ValueError: If autograd replaced a gradient instead of accumulating it.
        """

    @abc.abstractmethod
    def zero_grad(self):
        """Zeroes the gradients."""

    @abc.abstractmethod
    def close(self):
        """Frees the gradients and sets the gradients of the sharded parameters to ``None``."""


@dataclasses.dataclass(frozen=True, slots=True)
class _GradientSlot:
    """One parameter in the gradient buffer of a gathered bucket.

    Attributes:
        view: The gradient of the unsharded parameter, which autograd accumulates into.
        chunks: The padded chunks of the gradient, one row per rank.
    """

    view: GradientView
    chunks: Tensor


class GatheredReduction(Reduction):
    """The gradient buffer of a trainable gathered bucket and the reduce-scatter into its gradient shard."""

    def __init__(
        self,
        plan: GatheredBucketPlan,
        grad_dtype: torch.dtype,
        handles: Sequence[ParameterHandle],
        streams: SideStreams,
    ):
        """Constructs the ``GatheredReduction`` object.

        The gradient buffer has no memory until ``prepare()``. It belongs to the current stream, so the backward passes
        must run on it.

        Args:
            plan: The plan of the bucket.
            grad_dtype: The ``grad_dtype`` of the plan, which a trainable bucket has.
            handles: The parameters, in buffer order.
            streams: The side streams of the runtime.
        """
        gather_group = plan.gather_group
        self._gather_group = gather_group
        self._streams = streams

        parts = gather_group.size()
        self._buffer = ManagedBuffer(plan.numel, grad_dtype, torch.cuda.current_stream())
        self._buffer.acquire()
        self._slots: list[_GradientSlot] = []
        for handle, slot, place in zip(handles, plan.slots, chunk_places(plan, self._buffer.tensor), strict=True):
            grad = place[: slot.shape.numel()].view(slot.shape)
            self._slots.append(_GradientSlot(view=GradientView(handle=handle, grad=grad), chunks=place.view(parts, -1)))
        self._buffer.release(after=None)

        # The reduce-scatter writes the chunks of this rank, which lie in the same order.
        shard = torch.zeros((plan.shard_numel,), dtype=grad_dtype, device=self._buffer.tensor.device)
        local_views = [
            GradientView(handle=handle, grad=grad)
            for handle, grad in zip(handles, shard_places(plan, shard), strict=True)
        ]

        self._gradients = BucketGradients(
            tensor=shard, local_views=local_views, replica_process_groups=plan.replica_process_groups
        )

    @property
    def gradients(self) -> BucketGradients:
        """The gradient shard of this rank."""
        return self._gradients

    @property
    def handles(self) -> tuple[ParameterHandle, ...]:
        return tuple(slot.view.handle for slot in self._slots)

    def prepare(self):
        """Gives the gradient buffer zeroed memory for a backward pass and points the unsharded gradients at it.

        Raises:
            ValueError: If the final backward pass of the step already reduced the bucket, if the current stream is
                not the stream that constructed the reduction, or if an unsharded parameter got a gradient outside the
                regions of a pass that writes gradients.
        """
        self._gradients.require_unreduced()
        buffer = self._buffer
        # Autograd writes the gradient buffer on the current stream. On another stream than its home, the waits for
        # the reduce-scatter stream would order the wrong stream.
        buffer.require_writer()
        # The previous backward pass of this bucket can still have the buffer pending, so it keeps its memory.
        pending = self._streams.pending
        if not pending.take_back(buffer):
            pending.make_room()
            buffer.acquire()
        # On the compute stream: on the reduce-scatter stream, the backward pass would wait for all queued reductions.
        buffer.tensor.zero_()
        _attach_grads(slot.view for slot in self._slots)

    @torch.no_grad()
    def reduce(self, final: bool):
        """Reduce-scatters the gradients of the backward pass into the gradient shard.

        On the final pass, it also sums the shard across replicas.

        Args:
            final: Whether this is the final backward pass of the step.

        Raises:
            ValueError: If autograd replaced a gradient instead of accumulating it.
        """
        _check_accumulated(slot.view for slot in self._slots)
        _detach_grads(slot.view for slot in self._slots)
        stream = self._streams.reduce_scatter
        stream.wait_event(torch.cuda.current_stream().record_event())

        with torch.cuda.stream(stream):
            # The reduce-scatter needs the chunks of each rank next to each other. One collective per bucket, as in
            # the gather.
            source = torch.cat([slot.chunks for slot in self._slots], dim=1).view(-1)
            # After this copy, the reduce-scatter stream reads only its own temporaries.
            self._streams.pending.push(self._buffer, stream.record_event())
            shard = self._gradients.tensor
            output = torch.empty_like(shard)
            dist.reduce_scatter_single(output, source, op=dist.ReduceOp.SUM, group=self._gather_group)
            shard.add_(output)
        if final:
            all_reduce = self._streams.all_reduce
            all_reduce.wait_event(stream.record_event())
            with torch.cuda.stream(all_reduce):
                self._gradients.reduce_replicas()

    def _free_buffer(self):
        # A backward pass that raised leaves the unsharded gradients on the buffer.
        _detach_grads(slot.view for slot in self._slots)
        if self._buffer.allocated:
            # A pending buffer waits for its reads. A backward pass that raised leaves a buffer that it never reduced.
            self._streams.pending.take_back(self._buffer)
            self._buffer.release(after=None)

    def zero_grad(self):
        """Frees the gradient buffer and zeroes the gradient shard."""
        self._free_buffer()
        self._gradients.reset()

    def close(self):
        """Frees the gradient buffer and the gradient shard, and sets the sharded gradients to ``None``."""
        self._free_buffer()
        self._gradients.clear()


class LocalReduction(Reduction):
    """The gradients of a local bucket, which autograd accumulates into directly."""

    def __init__(self, plan: LocalBucketPlan, handles: Sequence[ParameterHandle], streams: SideStreams):
        """Constructs the ``LocalReduction`` object.

        It points the gradients of the sharded parameters at one flat buffer, which the unsharded parameters view in
        the backward passes.

        Args:
            plan: The plan of the bucket.
            handles: The parameters, in buffer order.
            streams: The side streams of the runtime.
        """
        self._streams = streams

        device = handles[0].unsharded.device
        tensor = torch.zeros((plan.numel,), dtype=plan.grad_dtype, device=device)
        # The gradient of each parameter in the flat buffer, for the unsharded and the sharded parameter alike.
        self._views = [
            GradientView(handle=handle, grad=grad)
            for handle, grad in zip(handles, local_places(plan, tensor), strict=True)
        ]

        self._gradients = BucketGradients(
            tensor=tensor, local_views=self._views, replica_process_groups=plan.replica_process_groups
        )

    @property
    def gradients(self) -> BucketGradients:
        """The full gradients of the parameters."""
        return self._gradients

    @property
    def handles(self) -> tuple[ParameterHandle, ...]:
        return tuple(view.handle for view in self._views)

    def prepare(self):
        """Points the unsharded gradients at the gradients for a backward pass.

        Raises:
            ValueError: If the final backward pass of the step already reduced the bucket, or if an unsharded
                parameter got a gradient outside the regions of a pass that writes gradients.
        """
        self._gradients.require_unreduced()
        _attach_grads(self._views)

    @torch.no_grad()
    def reduce(self, final: bool):
        """Sums the gradients across replicas on the final backward pass of the step.

        Args:
            final: Whether this is the final backward pass of the step.

        Raises:
            ValueError: If autograd replaced a gradient instead of accumulating it.
        """
        _check_accumulated(self._views)
        _detach_grads(self._views)
        if not final:
            return
        stream = self._streams.all_reduce
        stream.wait_event(torch.cuda.current_stream().record_event())
        with torch.cuda.stream(stream):
            self._gradients.reduce_replicas()

    def zero_grad(self):
        """Zeroes the gradients."""
        # A backward pass that raised leaves the unsharded gradients on the buffer.
        _detach_grads(self._views)
        self._gradients.reset()

    def close(self):
        """Frees the gradients and sets the gradients of the sharded parameters to ``None``."""
        _detach_grads(self._views)
        self._gradients.clear()
        self._views = []
