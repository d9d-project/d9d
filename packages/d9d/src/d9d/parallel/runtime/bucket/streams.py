import torch

from .buffer import PendingGradientBuffers


class SideStreams:
    """The streams that gather weights and reduce gradients, and the gradient buffers that they still read."""

    def __init__(self):
        """Constructs the ``SideStreams`` object."""
        self._gather = torch.cuda.Stream()
        self._reduce_scatter = torch.cuda.Stream()
        self._all_reduce = torch.cuda.Stream()
        self._pending = PendingGradientBuffers()

    @property
    def gather(self) -> torch.cuda.Stream:
        """The stream that gathers weights."""
        return self._gather

    @property
    def reduce_scatter(self) -> torch.cuda.Stream:
        """The stream that reduce-scatters the gradients of gathered buckets."""
        return self._reduce_scatter

    @property
    def all_reduce(self) -> torch.cuda.Stream:
        """The stream that sums the gradients across replicas.

        A separate stream lets the sums overlap with the reduce-scatters of the next buckets.
        """
        return self._all_reduce

    @property
    def pending(self) -> PendingGradientBuffers:
        """The gradient buffers that the reduce-scatter stream may still read."""
        return self._pending

    def wait_reductions(self):
        """Makes the current stream wait for the queued reductions, and frees the gradient buffers that they read."""
        current = torch.cuda.current_stream()
        current.wait_stream(self._reduce_scatter)
        current.wait_stream(self._all_reduce)
        self._pending.free_all()

    def close(self):
        """Makes the current stream wait for all side streams, and frees the pending gradient buffers."""
        torch.cuda.current_stream().wait_stream(self._gather)
        self.wait_reductions()
