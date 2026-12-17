import dataclasses

import torch.distributed as dist
from d9d.dist_context import DistributedResources


class EventLog:
    def __init__(self):
        self.events: list[str] = []


class LoggedResource:
    def __init__(self, spec: "LoggedResourceSpec"):
        self._spec = spec

    def close(self):
        if self._spec.group is not None:
            # Raises KeyError if the group is already destroyed.
            dist.get_process_group_ranks(self._spec.group)
        self._spec.log.events.append(f"close {self._spec.name}")
        if self._spec.fails_to_close:
            raise RuntimeError(f"failed to close {self._spec.name}")


@dataclasses.dataclass(frozen=True)
class LoggedResourceSpec:
    name: str
    log: EventLog
    fails_to_close: bool = False
    fails_to_build: bool = False
    dependency: "LoggedResourceSpec | None" = None
    group: dist.ProcessGroup | None = None

    def build(self, resources: DistributedResources) -> LoggedResource:
        if self.dependency is not None:
            resources.get(self.dependency)
        self.log.events.append(f"build {self.name}")
        if self.fails_to_build:
            raise RuntimeError(f"failed to build {self.name}")
        return LoggedResource(self)
