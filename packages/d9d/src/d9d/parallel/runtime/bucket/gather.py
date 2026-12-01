import dataclasses

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup

from ..plan import BucketPlan, chunk_places, local_tensor
from .buffer import ManagedBuffer
from .parameter import ParameterHandle, new_unsharded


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
        # The event after the gather on the gather stream, while the weights are gathering or gathered.
        self._gathered: torch.cuda.Event | None = None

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
        if self._gathered is not None:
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
            # A synchronous collective orders the current stream, here the gather stream, after it. The host does not
            # wait, and the gather stream can free the temporaries right after the copy below.
            dist.all_gather_single(gathered, source, group=self._gather_group)
            # The collective puts the chunks of one rank next to each other, but a parameter needs its own chunks next
            # to each other.
            chunks = [slot.chunks for slot in self._slots]
            torch.split_with_sizes_copy(
                gathered.view(self._gather_group.size(), -1), [chunk.shape[1] for chunk in chunks], dim=1, out=chunks
            )
            self._gathered = self._stream.record_event()

    @torch.no_grad()
    def finish(self):
        """Makes the current stream wait for the all-gather of the weights, if any."""
        # A group that keeps the weights of the previous one waits for the same event again, which costs nothing.
        if self._gathered is not None:
            torch.cuda.current_stream().wait_event(self._gathered)

    def free(self):
        """Frees the unsharded weights after the reads of the current stream.

        The gather stream waits for these reads before its next all-gather.
        """
        self._gathered = None
        self._buffer.release(after=torch.cuda.current_stream().record_event())

    def invalidate(self):
        """Drops the unsharded weights, also while they gather, so the next ``start()`` gathers the shards again."""
        if self._buffer.allocated:
            self.free()
