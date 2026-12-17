from types import TracebackType
from typing import Any, Protocol, Self, TypeVar, cast


class DistributedResource(Protocol):
    """Protocol for an object that holds state of process groups, e.g. a communication buffer."""

    def close(self):
        """Releases the state. All ranks that share the resource call it together."""
        ...


TResource = TypeVar("TResource", bound=DistributedResource)
TResource_co = TypeVar("TResource_co", bound=DistributedResource, covariant=True)


class DistributedResourceSpec(Protocol[TResource_co]):
    """Protocol for the specification of a distributed resource, which is also its key.

    Equal specifications denote one resource, so a specification is hashable, e.g. a frozen dataclass. It holds
    exactly what ``build()`` reads: a value that does not take part in the equality would be ignored when the
    resource already exists.
    """

    # Declared, so that the type checker rejects an unhashable specification, such as a dataclass that is not frozen.
    def __hash__(self) -> int: ...

    def build(self, resources: "DistributedResources", /) -> TResource_co:
        """Builds the resource. All ranks that share it call it together.

        Args:
            resources: The resources to take the dependencies of the resource from.

        Returns:
            The resource.
        """
        ...


class DistributedResources:
    """The resources of a distributed context that its process groups share, e.g. communication buffers.

    All ranks must request the resources in one order and skip those that they do not share, because building and
    closing can be collective. A specification holds only groups of this context. On exit without an exception, the
    ``with`` block closes the resources in the reverse order of building, so a resource closes before its
    dependencies. If the block raises, the resources stay, because closing them could wait for ranks that hang.
    """

    def __init__(self):
        """Constructs the ``DistributedResources`` object."""
        # In the order of building: a resource comes after the dependencies that its build() requested.
        self._resources: dict[DistributedResourceSpec[Any], DistributedResource] = {}
        self._building: set[DistributedResourceSpec[Any]] = set()
        self._closed = False

    def get(self, spec: DistributedResourceSpec[TResource]) -> TResource:
        """Returns the resource of the specification, and builds it on the first request.

        If ``build()`` raises, the registry keeps no resource of the specification, and the next request builds it
        again. The dependencies that ``build()`` already requested stay.

        Args:
            spec: The specification of the resource.

        Returns:
            The object that ``build()`` of the specification returned.

        Raises:
            RuntimeError: If the resources are closed.
            ValueError: If the specification depends on itself through ``build()``.
        """
        if self._closed:
            raise RuntimeError("The resources are closed. Request them inside the with block of init_dist_context().")
        if spec not in self._resources:
            if spec in self._building:
                raise ValueError(f"The specification ({spec!r}) depends on itself. Remove the cycle from build().")
            self._building.add(spec)
            try:
                resource = spec.build(self)
            finally:
                self._building.discard(spec)
            self._resources[spec] = resource
        # The specification built this resource, so it has the type of the specification.
        return cast(TResource, self._resources[spec])

    def close(self):
        """Closes the resources in the reverse order of building.

        It closes every resource even if another one fails, because closing can wait for the other ranks, which
        close all of them. Later requests raise.

        Raises:
            ExceptionGroup: If resources fail to close. It holds the error of each of them.
        """
        self._closed = True
        errors: list[Exception] = []
        # popitem() takes the last built resource, and removes it before its close(), so it never closes twice.
        while self._resources:
            _, resource = self._resources.popitem()
            try:
                resource.close()
            except Exception as error:  # ruff: ignore[blind-except] - raised in the group after the others close
                errors.append(error)
        if errors:
            raise ExceptionGroup("Failed to close distributed resources.", errors)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ):
        if exc_type is None:
            self.close()
