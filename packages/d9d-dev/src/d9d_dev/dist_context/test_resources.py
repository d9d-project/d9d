import contextlib
import dataclasses

import pytest
from d9d.dist_context import DistributedResources

from d9d_dev.dist_context.logged_resource import EventLog, LoggedResourceSpec


@pytest.mark.local
def test_get_builds_each_spec_once():
    log = EventLog()
    resources = DistributedResources()

    first = resources.get(LoggedResourceSpec("a", log))

    assert resources.get(LoggedResourceSpec("a", log)) is first
    assert resources.get(LoggedResourceSpec("b", log)) is not first
    assert log.events == ["build a", "build b"]


@pytest.mark.local
def test_failed_build_keeps_dependencies_and_retries():
    log = EventLog()
    resources = DistributedResources()
    dependency = LoggedResourceSpec("dependency", log)

    with pytest.raises(RuntimeError, match="failed to build broken"):
        resources.get(LoggedResourceSpec("broken", log, fails_to_build=True, dependency=dependency))
    with pytest.raises(RuntimeError, match="failed to build broken"):
        resources.get(LoggedResourceSpec("broken", log, fails_to_build=True, dependency=dependency))
    resources.close()

    # The second request builds again instead of reporting a cycle, and the dependency is built once and closes.
    assert log.events == ["build dependency", "build broken", "build broken", "close dependency"]


@pytest.mark.local
def test_close_reverses_order_and_raises_every_failure():
    log = EventLog()
    resources = DistributedResources()
    library = LoggedResourceSpec("library", log, fails_to_close=True)
    resources.get(LoggedResourceSpec("buffer", log, dependency=library))
    resources.get(LoggedResourceSpec("other", log, fails_to_close=True))

    with pytest.RaisesGroup(
        pytest.RaisesExc(RuntimeError, match="failed to close other"),
        pytest.RaisesExc(RuntimeError, match="failed to close library"),
    ):
        resources.close()

    # The dependency builds first and closes last, and the failures stop no other close.
    assert log.events == [
        "build library",
        "build buffer",
        "build other",
        "close other",
        "close buffer",
        "close library",
    ]
    with pytest.raises(RuntimeError, match="The resources are closed"):
        resources.get(LoggedResourceSpec("late", log))


@pytest.mark.local
@pytest.mark.parametrize("raises", [False, True])
def test_with_block_closes_only_without_error(raises):
    log = EventLog()
    with contextlib.suppress(RuntimeError), DistributedResources() as resources:
        resources.get(LoggedResourceSpec("a", log))
        if raises:
            raise RuntimeError("error in the block")

    assert log.events == (["build a"] if raises else ["build a", "close a"])


@dataclasses.dataclass(frozen=True)
class _SelfDependentSpec:
    def build(self, resources: DistributedResources) -> object:
        return resources.get(self)


@pytest.mark.local
def test_rejects_self_dependent_spec():
    with pytest.raises(ValueError, match=r"The specification \(_SelfDependentSpec\(\)\) depends on itself"):
        DistributedResources().get(_SelfDependentSpec())
