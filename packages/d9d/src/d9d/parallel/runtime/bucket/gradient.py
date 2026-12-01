import dataclasses
from collections.abc import Iterable, Sequence
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.tensor import DTensor

from d9d.parallel.placement import dist_grad_from_local

from ..plan import BucketPlan, chunk_places, chunk_width, local_tensor, shard_sizes
from .buffer import ManagedBuffer, PendingGradientBuffers
from .parameter import ParameterHandle, run_post_accumulate_hooks


def _check_accumulated(grads: Iterable[tuple[ParameterHandle, Tensor]]):
    for handle, grad in grads:
        if handle.unsharded.grad is not grad:
            raise ValueError(
                f"The gradient of the parameter ({handle.plan.name}) was replaced during the backward pass, e.g. by "
                "backward(create_graph=True). Call backward() without create_graph=True."
            )


class BucketGradients:
    """The flat gradients of a bucket on this rank, which the gradients of its sharded parameters view."""

    def __init__(
        self,
        tensor: Tensor,
        local_views: Sequence[tuple[ParameterHandle, Tensor]],
        replica_process_groups: Sequence[ProcessGroup],
    ):
        """Constructs the ``BucketGradients`` object.

        It zeroes the flat gradients and points the gradients of the sharded parameters at them.

        Args:
            tensor: The flat gradients: the gradient shard of this rank in a gathered bucket, the full gradients
                otherwise.
            local_views: Each parameter of the bucket with the view of ``tensor`` for its local gradient.
            replica_process_groups: The process groups that sum the gradients across replicas, in reduction order.
        """
        self._tensor = tensor
        self._replica_process_groups = replica_process_groups
        self._reduced = False
        # Each parameter with the gradient of its sharded parameter: a view of the flat gradients.
        self._views = [
            (handle, dist_grad_from_local(handle.plan.sharded.data, view))
            if isinstance(handle.plan.sharded.data, DTensor)
            else (handle, view)
            for handle, view in local_views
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
        for handle, view in self._views:
            handle.plan.sharded.grad = view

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
        for handle, view in self._views:
            if handle.plan.sharded.grad is not view:
                raise ValueError(
                    f"The gradient of the parameter ({handle.plan.name}) was replaced, so the runtime can neither "
                    "scale nor clear it. Change the gradient in place."
                )

    @torch.no_grad()
    def finish(self):
        """Runs the post-accumulate-grad hooks of the sharded parameters.

        A gradient that a hook replaces is copied back into the flat gradients.

        Raises:
            ValueError: If a hook set a gradient to ``None``.
        """
        for handle, view in self._views:
            sharded = handle.plan.sharded
            run_post_accumulate_hooks(handle)

            # The hooks can replace the gradient, as PyTorch allows, so its value goes back into the bucket.
            current = sharded.grad
            if current is view:
                continue
            if current is None:
                raise ValueError(
                    f"A hook set the gradient of the parameter ({handle.plan.name}) to None. Zero it in place, e.g. "
                    "with grad.zero_()."
                )
            view.copy_(current)
            sharded.grad = view

    def clear(self):
        """Sets the gradients of the sharded parameters to ``None`` and frees the flat gradients."""
        for handle, _ in self._views:
            handle.plan.sharded.grad = None
        self._tensor = self._tensor.new_empty(0)
        self._views = []


@dataclasses.dataclass(slots=True)
class _GradientSlot:
    """One parameter in the gradient buffer of a gathered bucket.

    Attributes:
        handle: The parameter.
        grad: The gradient of the unsharded parameter, which autograd accumulates into.
        chunks: The padded chunks of the gradient, one row per rank.
    """

    handle: ParameterHandle
    grad: Tensor
    chunks: Tensor


class ShardedReduction:
    """The gradient buffer of a trainable gathered bucket and the reduce-scatter into its gradient shard."""

    def __init__(
        self,
        plan: BucketPlan,
        gather_group: ProcessGroup,
        handles: Sequence[ParameterHandle],
        reduce_stream: torch.cuda.Stream,
        pending: PendingGradientBuffers,
    ):
        """Constructs the ``ShardedReduction`` object.

        It points the gradients of the unsharded parameters at the gradient buffer, which has no memory until
        ``prepare()``. The buffer belongs to the current stream, so the backward passes must run on it.

        Args:
            plan: The plan of the bucket.
            gather_group: The process group of the gather dimension, which reduce-scatters.
            handles: The parameters, in buffer order.
            reduce_stream: The stream that reduces gradients.
            pending: The gradient buffers that the reduce stream may still read.
        """
        self._gather_group = gather_group
        # The bucket is trainable, and plan_groups() rejects a trainable parameter without grad_dtype.
        grad_dtype = cast(torch.dtype, plan.grad_dtype)
        self._reduce_stream = reduce_stream
        self._pending = pending
        # Whether a reduce-scatter of this step already wrote the gradient shard.
        self._shard_written = False

        parts = gather_group.size()
        self._buffer = ManagedBuffer(plan.numel, grad_dtype, torch.cuda.current_stream())
        self._buffer.acquire()
        places = chunk_places(gather_group, plan.parameters, self._buffer.tensor)
        self._slots: list[_GradientSlot] = []
        for handle in handles:
            place = places[handle.plan.name]
            sharded = handle.plan.sharded
            grad = place[: sharded.numel()].view(sharded.shape)
            handle.unsharded.grad = grad
            self._slots.append(_GradientSlot(handle=handle, grad=grad, chunks=place.view(parts, -1)))
        self._buffer.release(after=None)

        # The reduce-scatter writes the chunks of this rank, which lie in the same order.
        rank = gather_group.rank()
        shard = torch.zeros((plan.numel // parts,), dtype=grad_dtype, device=self._buffer.tensor.device)
        local_views, offset = [], 0
        for handle in handles:
            sharded = handle.plan.sharded
            size = shard_sizes(sharded, parts)[rank]
            local_views.append((handle, shard[offset : offset + size].view(local_tensor(sharded.data).shape)))
            offset += chunk_width(sharded, parts)

        self._gradients = BucketGradients(
            tensor=shard, local_views=local_views, replica_process_groups=plan.replica_process_groups
        )

    @property
    def gradients(self) -> BucketGradients:
        """The gradient shard of this rank."""
        return self._gradients

    def prepare(self):
        """Gives the gradient buffer zeroed memory for a backward pass.

        Raises:
            ValueError: If the current stream is not the stream that constructed the reduction.
        """
        buffer = self._buffer
        # Autograd writes the gradient buffer on the current stream. On another stream than its home, the waits for
        # the reduce stream would order the wrong stream.
        buffer.require_writer()
        # The previous backward pass of this bucket can still have the buffer pending, so it keeps its memory.
        if not self._pending.take_back(buffer):
            self._pending.make_room()
            buffer.acquire()
        # On the compute stream: on the reduce stream, the backward pass would wait for all queued reductions.
        buffer.tensor.zero_()

    @torch.no_grad()
    def reduce(self, final: bool):
        """Reduce-scatters the gradients of the backward pass into the gradient shard.

        On the final pass, it also sums the shard across replicas.

        Args:
            final: Whether this is the final backward pass of the step.

        Raises:
            ValueError: If autograd replaced a gradient instead of accumulating it.
        """
        _check_accumulated((slot.handle, slot.grad) for slot in self._slots)
        stream = self._reduce_stream
        stream.wait_event(torch.cuda.current_stream().record_event())

        with torch.cuda.stream(stream):
            # The reduce-scatter needs the chunks of each rank next to each other. One collective per bucket, as in
            # the gather.
            source = torch.cat([slot.chunks for slot in self._slots], dim=1).view(-1)
            # After this copy, the reduce stream reads only its own temporaries.
            self._pending.push(self._buffer, stream.record_event())
            self._reduce_scatter(source)
            if final:
                self._gradients.reduce_replicas()

    def _reduce_scatter(self, source: Tensor):
        shard = self._gradients.tensor
        # The first reduction of a step lands on zeros, so it needs neither a temporary nor an addition.
        output = torch.empty_like(shard) if self._shard_written else shard
        dist.reduce_scatter_single(output, source, op=dist.ReduceOp.SUM, group=self._gather_group)
        if self._shard_written:
            shard.add_(output)
        self._shard_written = True

    def _free_buffer(self):
        if self._buffer.allocated:
            # A pending buffer waits for its reads. A backward pass that raised leaves a buffer that it never reduced.
            self._pending.take_back(self._buffer)
            self._buffer.release(after=None)

    def zero_grad(self):
        """Frees the gradient buffer and zeroes the gradient shard."""
        self._free_buffer()
        self._gradients.reset()
        self._shard_written = False

    def close(self):
        """Frees the gradient buffer and the gradient shard, and sets the sharded gradients to ``None``."""
        self._free_buffer()
        self._gradients.clear()


class ReplicatedReduction:
    """The gradients of trainable parameters without a gather, which autograd accumulates into directly."""

    def __init__(self, plan: BucketPlan, handles: Sequence[ParameterHandle], reduce_stream: torch.cuda.Stream):
        """Constructs the ``ReplicatedReduction`` object.

        It points the gradients of the sharded and unsharded parameters at one flat buffer.

        Args:
            plan: The plan of the bucket.
            handles: The parameters, in buffer order.
            reduce_stream: The stream that reduces gradients.
        """
        self._reduce_stream = reduce_stream

        device = handles[0].unsharded.device
        # The bucket is trainable, and plan_groups() rejects a trainable parameter without grad_dtype.
        tensor = torch.zeros((plan.numel,), dtype=cast(torch.dtype, plan.grad_dtype), device=device)
        # Each parameter with its gradient in the flat buffer, for the unsharded and the sharded parameter alike.
        self._grads: list[tuple[ParameterHandle, Tensor]] = []
        offset = 0
        for handle in handles:
            size = handle.unsharded.numel()
            grad = tensor[offset : offset + size].view(handle.unsharded.shape)
            handle.unsharded.grad = grad
            self._grads.append((handle, grad))
            offset += size

        self._gradients = BucketGradients(
            tensor=tensor, local_views=self._grads, replica_process_groups=plan.replica_process_groups
        )

    @property
    def gradients(self) -> BucketGradients:
        """The full gradients of the parameters."""
        return self._gradients

    @torch.no_grad()
    def reduce(self, final: bool):
        """Sums the gradients across replicas on the final backward pass of the step.

        Args:
            final: Whether this is the final backward pass of the step.

        Raises:
            ValueError: If autograd replaced a gradient instead of accumulating it.
        """
        _check_accumulated(self._grads)
        if not final:
            return
        stream = self._reduce_stream
        stream.wait_event(torch.cuda.current_stream().record_event())
        with torch.cuda.stream(stream):
            self._gradients.reduce_replicas()

    def zero_grad(self):
        """Zeroes the gradients."""
        self._gradients.reset()

    def close(self):
        """Frees the gradients and sets the gradients of the sharded parameters to ``None``."""
        self._gradients.clear()
        self._grads = []


AnyReduction = ShardedReduction | ReplicatedReduction
