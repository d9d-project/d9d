import dataclasses
from typing import cast

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from ..plan import BucketPlan, chunk_places, local_tensor
from .buffer import ManagedBuffer
from .parameter import ParameterHandle, new_unsharded


@dataclasses.dataclass(slots=True)
class _PendingGather:
    """A started all-gather.

    Attributes:
        work: The running collective.
        gathered: The output: the chunks of all parameters of each rank, rank after rank.
        source: The input. It must stay alive until the collective ends.
    """

    work: dist.Work
    gathered: Tensor
    source: Tensor


@dataclasses.dataclass(slots=True)
class _WeightSlot:
    """One parameter in the weight buffer.

    Attributes:
        handle: The parameter, whose unsharded parameter views the weight buffer.
        chunks: The padded chunks of the parameter in the weight buffer, one row per rank.
    """

    handle: ParameterHandle
    chunks: Tensor


class WeightGather:
    """The unsharded weights of a gathered bucket, which one all-gather fills from the shards of all ranks."""

    def __init__(self, plan: BucketPlan, gather_group: ProcessGroup, gather_stream: torch.cuda.Stream):
        """Constructs the ``WeightGather`` object.

        It creates the unsharded parameters, which have no memory until ``start()``.

        Args:
            plan: The plan of the bucket.
            gather_group: The process group of the gather dimension.
            gather_stream: The stream that gathers the weights and owns their memory.
        """
        self._gather_group = gather_group
        self._stream = gather_stream
        self._ready = False
        self._pending: _PendingGather | None = None

        self._buffer = ManagedBuffer(plan.numel, plan.dtype, gather_stream)
        # The views need memory to be created. The parameters view one Storage, so one resize frees all of them.
        self._buffer.acquire()
        places = chunk_places(gather_group, plan.parameters, self._buffer.tensor)
        self._slots: list[_WeightSlot] = []
        for parameter in plan.parameters:
            place = places[parameter.name]
            unsharded = new_unsharded(parameter, place[: parameter.sharded.numel()].view(parameter.sharded.shape))
            handle = ParameterHandle(plan=parameter, unsharded=unsharded, hook=None)
            # Views of .data, because a write to the weights bumps the version that saved graphs check.
            self._slots.append(_WeightSlot(handle=handle, chunks=place.data.view(gather_group.size(), -1)))
        self._buffer.release(after=None)

    @property
    def handles(self) -> list[ParameterHandle]:
        """The parameters of the bucket, whose unsharded parameters view the weight buffer."""
        return [slot.handle for slot in self._slots]

    @torch.no_grad()
    def start(self, weights_written: torch.cuda.Event):
        """Starts the all-gather, unless the weights are ready or already gathering.

        Args:
            weights_written: The event after the latest writes to the sharded weights.
        """
        if self._pending is not None or self._ready:
            return

        self._buffer.acquire()

        # The optimizer writes the sharded weights on the compute stream, and the gather reads them.
        self._stream.wait_event(weights_written)
        with torch.cuda.stream(self._stream):
            pieces = []
            for slot in self._slots:
                shard = local_tensor(slot.handle.plan.sharded.data).reshape(-1)
                pieces.append(shard)
                if shard.numel() < slot.chunks.shape[1]:
                    pieces.append(shard.new_zeros(slot.chunks.shape[1] - shard.numel()))

            # One collective per bucket: many small collectives cost more launches and reach less bandwidth than one
            # large one.
            source = torch.cat(pieces)
            gathered = source.new_empty(source.numel() * self._gather_group.size())
            work = dist.all_gather_single(gathered, source, group=self._gather_group, async_op=True)

        # PyTorch types the result as optional, but async_op=True always returns the work handle.
        self._pending = _PendingGather(cast(dist.Work, work), gathered, source)

    @torch.no_grad()
    def finish(self):
        """Makes the current stream wait for the started all-gather, if any."""
        if self._pending is None:
            return
        pending = self._pending
        self._pending = None

        with torch.cuda.stream(self._stream):
            # Inside the stream: a collective orders only the stream that waits for it.
            pending.work.wait()
            chunks = [slot.chunks for slot in self._slots]
            widths = [chunk.shape[1] for chunk in chunks]
            rows = pending.gathered.view(self._gather_group.size(), -1)
            torch.split_with_sizes_copy(rows, widths, dim=1, out=chunks)
            ready = self._stream.record_event()

        torch.cuda.current_stream().wait_event(ready)
        # The weights stay valid until they are freed, so a later start() does nothing.
        self._ready = True

    def free(self):
        """Frees the unsharded weights after the reads of the current stream.

        The gather stream waits for these reads before its next all-gather.
        """
        self._ready = False
        self._buffer.release(after=torch.cuda.current_stream().record_event())

    def invalidate(self):
        """Drops the unsharded weights, also while they gather, so the next ``start()`` gathers the shards again."""
        self.finish()
        if self._buffer.allocated:
            self.free()
