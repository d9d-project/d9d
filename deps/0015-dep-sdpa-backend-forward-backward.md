---
DEP: 0015
Title: SDPA Backends with Log-Sum-Exp, Explicit Windows and Sinks
Author: Maksim Afanasev @mrapplexz
Type: Feature
---

# SDPA Backends with Log-Sum-Exp, Explicit Windows and Sinks

## Abstract

An SDPA backend of d9d is an autograd module that returns only the attention output, with a mask fixed by a flag. So a layer cannot split the keys of a query into several calls and merge them, and context parallelism cannot reuse a backend.

This DEP turns a backend into forward and backward functions that also pass the log-sum-exp. Public functions merge calls and apply a sink. The mask becomes an explicit window of each call.

## Motivation

Context parallelism splits the keys of a query into several calls, e.g. ring steps and halos. A layer can do the same to attend to near keys with a window and to far keys from a minimum distance. The current backends cannot take part in such a split:

*   **No log-sum-exp**: `SdpaBackend.__call__()` returns only the output, so the caller cannot merge two calls.
*   **Own autograd**: Each backend runs its own autograd function, so its backward reads its own output, not the merged one.
*   **Implicit masks**: `VarlenMetadata` has one `cu_seqlens` and the mask is `is_causal` plus a fixed window. So a call cannot have keys before its queries, or a minimum distance.

## Design Proposal

### Windows

The mask of a call is `window_size: tuple[int | None, int | None]`, as in FlashAttention and Hugging Face. A query sees the keys of its segment at most `left` positions before it and at most `right` positions after it. `None` leaves a side unbounded, and a negative `right` makes the query skip its last `-right` keys.

Causal attention is `(None, 0)`, bidirectional `(None, None)`, a causal window of 1024 keys `(1023, 0)`, and skipping the last 1024 keys `(None, -1024)`. A window must not be empty, so `-right` must not exceed `left`.

### Calls

A **call** computes attention of queries over one **key block** with one window. Every call is varlen, so the tensors have no batch dimension.

```python
TQueryInputs = TypeVar("TQueryInputs", bound=TensorTree | None)
TCommonInputs = TypeVar("TCommonInputs", bound=TensorTree | None)


@dataclasses.dataclass
class SdpaQueries(Generic[TQueryInputs, TCommonInputs]):
    """The queries of an attention computation.

    Attributes:
        query: Shape: ``(total_q, num_heads, head_dim)``.
        cu_seqlens_q: The first query of each segment, then ``total_q``, in ``torch.int32`` on the device.
            Shape: ``(num_segments + 1,)``.
        max_seqlen_q: The largest number of queries of a segment.
        scale: The softmax scaling factor.
        query_inputs: Extra kernel inputs per query and head, or ``None``. Every tensor of the PyTree has the shape
            ``(total_q, num_heads, ...)``.
        common_inputs: Extra kernel inputs shared by all queries, without a head dimension, or ``None``.
    """


@dataclasses.dataclass
class SdpaKeyBlock:
    """Keys and values that the queries attend to with one window. Segment ``i`` of the keys belongs to segment ``i``
    of the queries, and both have consecutive positions.

    Attributes:
        key: Shape: ``(total_k, num_kv_heads, head_dim)``.
        value: Shape: ``(total_k, num_kv_heads, v_head_dim)``.
        cu_seqlens_k: The first key of each segment, then ``total_k``, in ``torch.int32`` on the device.
            Shape: ``(num_segments + 1,)``.
        max_seqlen_k: The largest number of keys of a segment.
        keys_behind: How many positions the last key is behind the last query, the same for every segment with
            keys.
        window_size: The keys of its segment that a query sees, as ``(left, right)``.
    """


@dataclasses.dataclass
class SdpaOutput:
    """The result of attention.

    Attributes:
        out: Shape: ``(total_q, num_heads, v_head_dim)``.
        lse: The log-sum-exp of the scaled scores of the visible keys and the sink, in ``torch.float32``.
            Shape: ``(num_heads, total_q)``.
    """
```

*   **Empty queries**: A query that sees no key gets a zero output, a log-sum-exp of `-inf` and zero gradients, without NaN. `-inf` is the identity of a merge.
*   **One offset per call**: `keys_behind` is a host integer, because FlashAttention takes one window per call. Segments that need different offsets go to different calls.
*   **Extra inputs**: They let a kernel of your own take, e.g., a learned bias per query and head. It defines their structure and brings its own reference implementation. Their types are the type parameters of `SdpaQueries`, `SdpaGradients` and `SdpaBackend`, so the type checker rejects extra inputs for a built-in backend, which is an `SdpaBackend[None, None]`.
*   **Two kinds of extra inputs**: `query_inputs` follow the queries when context parallelism reshards them over heads, and `common_inputs` stay on every rank.

### Backend Protocol

`SdpaBackend` becomes two functions without autograd.

```python
class SdpaBackend(Protocol[TQueryInputs, TCommonInputs]):
    """Protocol for scaled dot-product attention (SDPA) backends."""

    def forward(self, queries: SdpaQueries[TQueryInputs, TCommonInputs], keys: SdpaKeyBlock) -> SdpaOutput:
        """Computes attention over one key block, with the output in the dtype of the values.

        Raises:
            ValueError: If the kernel cannot run the window at this ``keys_behind``.
        """

    def backward(
        self,
        queries: SdpaQueries[TQueryInputs, TCommonInputs],
        keys: SdpaKeyBlock,
        merged: SdpaOutput,
        grad_out: torch.Tensor,
        grad_lse: torch.Tensor | None,
    ) -> SdpaGradients[TQueryInputs, TCommonInputs]:
        """Computes the gradients that flow through one key block.

        Args:
            queries: The queries.
            keys: The key block.
            merged: The merged result of all key blocks of these queries and the sink.
            grad_out: The gradient of ``merged.out``.
            grad_lse: The gradient of ``merged.lse``, or ``None`` if nothing reads it.

        Returns:
            The gradients of the queries, keys, values and extra inputs. The gradient of ``common_inputs`` covers
            only this call, so the caller sums it over the calls.
        """
```

The backward of FlashAttention computes the probabilities from `merged.lse` and uses `D = rowsum(grad_out * merged.out) - grad_lse`. Then the gradients of each block are exact, and every block gets the whole `grad_lse`. So a caller saves only the merged result. A backend pads the head dimensions that its kernel needs. It converts the log-sum-exp of empty queries between `-inf` and the value of its kernel.

### Merges, Sinks and Autograd

```python
def merge_sdpa_outputs(outputs: Sequence[SdpaOutput], sink: torch.Tensor | None = None) -> SdpaOutput:
    """Merges results over disjoint keys of the same queries into one softmax, with the output in ``torch.float32``.

    The merge is associative, so a schedule can merge blocks as they arrive and pass the sink last. The sink is a
    key with the scaled score ``sink`` and a zero value. Shape of ``sink``: broadcastable to
    ``(num_heads, total_q)``, e.g. ``(num_heads, 1)`` for a sink per head.
    """


def sdpa_sink_gradient(
    merged: SdpaOutput, grad_out: torch.Tensor, grad_lse: torch.Tensor | None, sink: torch.Tensor
) -> torch.Tensor:
    """Computes the gradient of the sink from a merged result that includes it."""


def sdpa(
    queries: SdpaQueries[TQueryInputs, TCommonInputs],
    keys: Sequence[SdpaKeyBlock],
    backend: SdpaBackend[TQueryInputs, TCommonInputs],
    sink: torch.Tensor | None = None,
) -> SdpaOutput:
    """Computes one softmax of the queries over the visible keys of all blocks and the sink, with autograd.

    No query must see the same key in two blocks.

    Raises:
        ValueError: If ``keys`` is empty.
    """
```

*   **Without autograd**: `merge_sdpa_outputs()` and `sdpa_sink_gradient()` serve `sdpa()` and the schedules of DEP-0016. The sink gradient is `exp(sink - lse) * (grad_lse - rowsum(grad_out * out))`, summed over queries for a sink per head. With `lse = -inf`, the weights are zero, not NaN.
*   **`sdpa()`**: It saves the inputs and the merged result, and its backward calls `backend.backward()` per block. A backend gets `grad_lse` only if the caller reads the returned log-sum-exp.
*   **Sinks**: The layer holds the sink, so a merge counts it once, it can vary per token, and every backend supports it. Today FA4 and eager put it into the kernel, and FA2 and PyTorch reject it.

### Built-in Backends

*   **FlashAttention 4**: Every window and `grad_lse`. Its kernel reads a negative window side as unbounded. So a `right` below `-keys_behind` skips the last keys of each segment with `seqused_k`, and a `left` below `keys_behind` skips the last queries with `seqused_q`.
*   **FlashAttention 2 and PyTorch**: The FA2 kernel and the aten flash kernel run a window only if `-right <= keys_behind <= left`. Otherwise they would read a negative window side as unbounded. The kernel also replaces a right side of at least `max_seqlen_k`, so a call with more queries than keys runs only if the replacement still reaches the first key of every query. No `grad_lse`.
*   **Eager**: Every window and `grad_lse`, in any dtype on any device. It pads the segments to `max_seqlen` on the device, without a loop or a sync. The tests compare the other backends with it.

The FlashAttention backends call internal functions, because only these take a merged result in the backward pass. TransformerEngine does the same for FA4. These functions can change between releases, so d9d pins the exact version of FA4.

`SdpaParameters` becomes `window_sizes` and `needs_lse_gradient`. A backend raises at construction if it cannot serve them at `keys_behind` 0. `build_sdpa_backend()` picks the first installed backend that serves them: FA4, FA2, PyTorch on a GPU of compute capability 8.0 or higher, eager (DEP-0008).

`GroupedQueryAttention` and `MultiHeadLatentAttention` take a `window_size` instead of `is_causal` and call `sdpa()`. They lose `attention_mask`: no decoder layer passes it, FlashAttention rejects it, and it cannot be split across ranks. Right padding can be its own segment per row, built on the device from the lengths. `MultiHeadLatentAttention` stops padding its values, because the backends pad, so `v_head_dim` can exceed the head dimension of the queries.

## Usage

```python
class NearFarAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int):
        super().__init__()
        self.kernel = MyKernel()
        self.proj = nn.Parameter(torch.zeros(16, 1024))
        self.sink_proj = nn.Linear(hidden_size, num_heads)
        # Near keys with a window of 1024, far keys from 1024 positions back.
        self._windows = ((1023, 0), (None, -1024))
        self._scale = head_dim**-0.5

    def forward(self, hidden, query, key, value, rel_states, varlen: VarlenMetadata):
        queries = SdpaQueries(query, varlen.cu_seqlens, varlen.max_seqlen, self._scale, rel_states, self.proj)
        blocks = [SdpaKeyBlock(key, value, varlen.cu_seqlens, varlen.max_seqlen, 0, w) for w in self._windows]
        return sdpa(queries, blocks, self.kernel, sink=self.sink_proj(hidden).T).out
```

## Backward Compatibility

*   **Custom backends**: Implement `forward()` and `backward()` instead of `__call__()`.
*   **Layers**: `is_causal=True` becomes `window_size=(None, 0)`. Drop `attention_mask`, and describe padding as segments.
*   **`SdpaParameters`**: `num_sinks` and `needs_attention_mask` are removed, and `window_size` becomes `window_sizes`, one per key block. The FA4 and eager backends lose `sinks`, which no layer of d9d sets.
*   **PyTorch backend**: `TorchSdpaBackendConfig.backends` and `TorchSdpaBackendType` are removed, so a `D9D_BACKEND_AUTO_SDPA` value with `backends` fails validation. For `torch.float32` or GPUs below compute capability 8.0, use eager.
*   **FA4**: The extra pins one version of `flash-attn-4`.

## Alternatives Considered

### Autograd per call

Each call could run its own autograd function, merged with PyTorch operations. Then every call saves its output, every backend needs `grad_lse`, and the gradient of `torch.logsumexp()` is NaN for empty queries.

### Other PyTorch kernels

The public `varlen_attn()` returns the log-sum-exp, but its backward does not take a merged result. The aten efficient kernel aligns a causal mask differently when a segment has more queries than keys.

### FlexAttention and `score_mod` of FA4

Both take masks and biases as functions. FlexAttention needs `torch.compile`, and `score_mod` ties every backend to the CuTe DSL. A schedule of DEP-0016 cannot read a function to find the keys that a rank needs.

### Sinks inside the kernel

FA4 adds `learnable_sink` in its kernel and saves one pass. But every backend would implement it, a merge would count it per call, and it cannot vary per token.

## Deferred Work

*   **Other masks**: The `mask_mod` of FA4 would add block-sparse and prefix masks. No layer of d9d needs them yet.
*   **Several offsets per call**: Completions that share a prompt need one offset each, so they take one call each today.
*   **Deterministic backward**: The `deterministic` flag of FA4 would make gradients reproducible at some cost in speed.
