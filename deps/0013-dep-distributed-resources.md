---
DEP: 0013
Title: Distributed Resources
Author: Maksim Afanasev @mrapplexz
Type: Feature
Implemented: #207
---

# DEP-0013: Distributed Resources

## Abstract

Some libraries keep state that the ranks of a process group share and release together, before the job destroys the group. d9d has no owner for such state, so it lives in module globals that nothing releases.

This DEP adds distributed resources to `DistributedContext`. A specification builds each resource once and serves as its key. `init_dist_context()` closes the resources before it destroys the groups. DEP-0012 says that the context holds only data, and this DEP changes that.

## Motivation

*   **No release**: `MoELayer` keeps its DeepEP buffer in the module global `_buffer` of `d9d.nn.moe.communications.deepep`. Nothing closes it, so its destructor releases it at an arbitrary point.
*   **Release in the destructor**: The docstring of the DeepEP `Buffer` warns that a release in the destructor may hang the exception handling of Python. The explicit `destroy()` needs an owner that all ranks of the group call together.

## Design Proposal

This DEP introduces three public entities in `d9d.dist_context`:

```python
class DistributedResource(Protocol):
    """Protocol for an object that holds state of process groups, e.g. a communication buffer."""

    def close(self):
        """Releases the state. All ranks that share the resource call it together."""


class DistributedResourceSpec(Protocol[TResource_co]):
    """Protocol for the specification of a distributed resource, which is also its key."""

    def __hash__(self) -> int: ...

    def build(self, resources: "DistributedResources", /) -> TResource_co:
        """Builds the resource. All ranks that share it call it together."""


class DistributedResources:
    """The distributed resources of a context. On exit of its with block without an error, it closes them."""

    def get(self, spec: DistributedResourceSpec[TResource]) -> TResource:
        """Returns the resource of the specification, and builds it on the first request."""

    def close(self):
        """Closes the resources in the reverse order of building."""
```

`DistributedContext` gets the property `resources`, which `init_dist_context()` builds.

*   **The specification is the key**: Many callers need one object, e.g. every pipeline stage of a rank. So equal specifications return one resource. A specification holds everything that `build()` reads, or a caller gets a resource built from other values. It holds nothing else, or equal resources get built twice. State that changes later, such as the size of a buffer, goes through methods of the resource.
*   **Own groups**: A specification holds only groups of the context that it is requested from. The context closes its resources before it destroys its own groups, not the groups of another context.
*   **Dependencies**: `build()` requests the resources that it needs. They exist before their dependent, so `close()` releases them after it.
*   **Closing**: `close()` closes every resource even if some fail, because the other ranks wait for each close. Then it raises an `ExceptionGroup` with every failure.
*   **Groups**: `init_dist_context()` closes the resources before it destroys the groups. If the block raises, the resources stay open, like the groups in DEP-0012. If a resource fails to close, the groups stay too.
*   **Order**: All ranks request the resources in one order, and each rank skips those that it does not share. Building and closing can be collective, and only one order rules out a deadlock between three ranks. Collective methods of the resources follow the same rule. In practice, the same setup code requests the resources, e.g. a `parallelize_*` function.

## Usage

```python
@dataclasses.dataclass(frozen=True)
class CommunicationBufferSpec:
    group: dist.ProcessGroup

    def build(self, resources: DistributedResources) -> CommunicationBuffer:
        return CommunicationBuffer(self.group)


buffer = dist_context.resources.get(CommunicationBufferSpec(group))
```

## Backward Compatibility

None. Only `init_dist_context()` builds a `DistributedContext`, so its new constructor argument changes no user code.

## Alternatives Considered

### Module Globals with Teardown Callbacks

Megatron-LM keeps the buffers in module globals and registers callbacks that drop them before it destroys its groups. Code then reaches for a global instead of getting the object from its caller. The state belongs to the process, so two contexts, such as those of the test fixture of d9d, share it.

### A Context Manager per Library

Each library could get its own `with` block next to `init_dist_context()`. Every script then adds a block per library and passes each object through the configurators to the model provider.

### The Resource Class as the Key

A key of the resource class and a group names the kind of a resource, not the instance. Two configurations on one group then collide. `DistributedResources` would also dictate the constructor of every resource class.

### `contextlib.ExitStack` for Closing

`ExitStack` runs every callback, but it raises only one error and drops the others. An `ExceptionGroup` keeps every error.

## Deferred Work

*   **DeepEP buffer**: `MoELayer` takes its buffer from the distributed resources. The rework of the MoE communication backends does it, because it changes how the layer gets its communication.
*   **Release during sleep**: A colocated RL job could free the resources during a rollout with `SleepTag.COMMS`. `TrainSleeper` does not implement this tag yet, and the resources would need to implement `Offloadable`.
