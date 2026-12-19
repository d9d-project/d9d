import dataclasses

import torch
import torch.distributed as dist
from torch import Tensor

from d9d.parallel.placement import local_tensor

from ..plan import GatheredBucketPlan, chunk_places
from .buffer import ManagedBuffer
from .parameter import ParameterHandle


@dataclasses.dataclass(frozen=True, slots=True)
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

    def __init__(self, plan: GatheredBucketPlan, gather_stream: torch.cuda.Stream):
        """Constructs the ``WeightGather`` object.

        It creates the unsharded parameters, which have no memory until ``start()``.

        Args:
            plan: The plan of the bucket.
            gather_stream: The stream that gathers the weights and owns their memory.
        """
        self._gather_group = plan.gather_group
        self._widths = [slot.width for slot in plan.slots]
        self._stream = gather_stream
        # The event after the gather on the gather stream, while the weights are gathering or gathered.
        self._gathered: torch.cuda.Event | None = None
        # The regions and prefetches of the passes that use the weights.
        self._holders = 0

        self._buffer = ManagedBuffer(plan.numel, plan.dtype, gather_stream)
        # The views need memory to be created. The parameters view one Storage, so one resize frees all of them.
        self._buffer.acquire()
        self._slots: list[_WeightSlot] = []
        for slot, place in zip(plan.slots, chunk_places(plan, self._buffer.tensor), strict=True):
            sharded = slot.parameter.sharded
            handle = ParameterHandle.over_buffer(slot.parameter, place[: sharded.numel()].view(sharded.shape))
            # Views of .data, because a write to the weights bumps the version that saved graphs check.
            self._slots.append(_WeightSlot(handle=handle, chunks=place.data.view(self._gather_group.size(), -1)))
        self._buffer.release(after=None)

    @property
    def handles(self) -> tuple[ParameterHandle, ...]:
        """The parameters of the bucket, in buffer order. Their unsharded parameters view the weight buffer."""
        return tuple(slot.handle for slot in self._slots)

    def hold(self):
        """Marks a new user of the weights, e.g. a region or a prefetch.

        The weights stay until every user releases them, or until ``free()``.
        """
        self._holders += 1

    def release(self):
        """Marks the end of a use of the weights, and frees them after the last one."""
        self._holders -= 1
        if self._holders == 0:
            self.free()

    @torch.no_grad()
    def start(self, weights_written: torch.cuda.Event):
        """Starts the all-gather, unless the weights are ready or already gathering.

        Args:
            weights_written: The event after the latest writes to the sharded weights.
        """
        if self._gathered is not None:
            return

        self._buffer.acquire()
        try:
            self._gathered = self._gather(weights_written)
        except BaseException:
            # Without the event, the weights count as dropped, so they must hold no memory.
            self._buffer.release(after=None)
            raise

    def _gather(self, weights_written: torch.cuda.Event) -> torch.cuda.Event:
        # The optimizer writes the sharded weights on the compute stream, and the gather reads them.
        self._stream.wait_event(weights_written)
        with torch.cuda.stream(self._stream):
            parts = self._gather_group.size()
            # One collective per bucket: many small collectives cost more launches and reach less bandwidth than one
            # large one.
            gathered = self._buffer.tensor.new_empty(self._buffer.tensor.numel())
            # The input is the part of the output that this rank fills, so it needs no copy of its own. The padding
            # of short shards stays uninitialized, because no unsharded parameter views it.
            own = gathered.view(parts, -1)[self._gather_group.rank()]
            shards = [local_tensor(slot.handle.plan.sharded.data).reshape(-1) for slot in self._slots]
            torch._foreach_copy_(
                [piece[: shard.numel()] for piece, shard in zip(own.split(self._widths), shards, strict=True)], shards
            )
            # A synchronous collective orders the current stream, here the gather stream, after it. The host does not
            # wait, and the gather stream can free the output right after the copy below.
            dist.all_gather_single(gathered, own, group=self._gather_group)
            # The collective puts the chunks of one rank next to each other, but a parameter needs its own chunks next
            # to each other.
            torch.split_with_sizes_copy(
                gathered.view(parts, -1), self._widths, dim=1, out=[slot.chunks for slot in self._slots]
            )
            return self._stream.record_event()

    @torch.no_grad()
    def wait(self):
        """Makes the current stream wait for the all-gather of the weights, if any."""
        # A group that keeps the weights of the previous one waits for the same event again, which costs nothing.
        if self._gathered is not None:
            torch.cuda.current_stream().wait_event(self._gathered)

    def free(self):
        """Frees the unsharded weights after the reads of the current stream, also while they gather or are held.

        The next ``start()`` gathers the sharded weights again. The gather stream waits for these reads before it
        reuses the memory. Without weights, it does nothing.
        """
        if not self._buffer.allocated:
            return
        self._gathered = None
        self._buffer.release(after=torch.cuda.current_stream().record_event())

    def close(self):
        """Frees the unsharded weights and releases the unsharded parameters."""
        self.free()
        for slot in self._slots:
            slot.handle.release()
