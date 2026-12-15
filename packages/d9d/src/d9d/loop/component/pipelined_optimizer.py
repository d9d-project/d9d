from typing import Any

import torch
from torch.profiler import record_function

from d9d.offload import Offloadable, OffloadContext, OffloadedTensor, OnloadContext, offload_tensor, onload_tensor
from d9d.optim import OptimizerProtocol
from d9d.rng import fork_rng_child


def _state_dict_with_placeholders(optimizer: torch.optim.Optimizer) -> tuple[dict[str, Any], list[int]]:
    state_dict = optimizer.state_dict()
    params = [param for group in optimizer.param_groups for param in group["params"]]
    indices = [index for group in state_dict["param_groups"] for index in group["params"]]
    missing = [param.requires_grad and param not in optimizer.state for param in params]
    if not any(missing):
        return state_dict, []

    # Distributed Checkpoint saves and loads only tensors that exist, and an optimizer creates the state of a parameter
    # on its first step with a gradient. A step on zero gradients at a zero learning rate creates it, as
    # _init_optim_state() in torch.distributed.checkpoint.state_dict does. The step can draw from the global
    # generators, and the loop seeds them again before each training step.
    grads = [param.grad for param in params]
    for param, is_missing in zip(params, missing, strict=True):
        param.grad = torch.zeros_like(param) if is_missing else None
    for group in optimizer.param_groups:
        group["lr"] = torch.zeros_like(group["lr"]) if torch.is_tensor(group["lr"]) else 0.0
    optimizer.step()
    for param, grad in zip(params, grads, strict=True):
        param.grad = grad

    # The step changes more than the state of the parameters, e.g. the learning rate or the generator of
    # StochasticAdamW. The state dict holds everything the optimizer needs to resume, so the one from before the step
    # gives the rest of the checkpoint, and loading it undoes the step.
    state_dict_with_placeholders = {**state_dict, "state": optimizer.state_dict()["state"]}
    optimizer.load_state_dict(state_dict)
    placeholders = [index for index, is_missing in zip(indices, missing, strict=True) if is_missing]
    return state_dict_with_placeholders, placeholders


class PipelinedOptimizer(OptimizerProtocol, Offloadable):
    """Optimizer that combines the optimizers of all stages hosted on a pipeline-parallel rank.

    With pipeline parallelism, one rank can host several stages, each with its own parameters and
    optimizer. This class exposes them as one optimizer.
    """

    def __init__(self, optimizers: dict[int, torch.optim.Optimizer]):
        """Constructs the ``PipelinedOptimizer`` object.

        Args:
            optimizers: One optimizer per stage hosted on this rank, keyed by the global index of the stage.
        """
        super().__init__()

        self._optimizers = optimizers
        self._offload_mirror: dict[tuple[int, int, str], OffloadedTensor] | None = None

    def state_dict(self) -> dict[str, Any]:
        """Returns the state of every optimizer, with state for every trainable parameter.

        A parameter that has no state yet gets placeholder state, which ``placeholders`` lists by stage. The optimizers
        keep no placeholder state, so their steps stay the same as without the call.

        Returns:
            The state dict.
        """
        state_dict: dict[str, Any] = {}
        placeholders: dict[str, list[int]] = {}
        for stage_index, optimizer in self._optimizers.items():
            stage_key = f"stage_{stage_index}"
            stage_state, placeholders[stage_key] = _state_dict_with_placeholders(optimizer)
            # Distributed Checkpoint loads a value that is not a tensor, e.g. the step of StochasticAdamW, under the
            # string of an integer key, so the state of each parameter goes under the string of its index.
            state = {str(index): value for index, value in stage_state["state"].items()}
            state_dict[stage_key] = {**stage_state, "state": state}
        state_dict["placeholders"] = placeholders
        return state_dict

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Loads the state of every optimizer and drops the placeholder state.

        Args:
            state_dict: The state dict from ``state_dict()``.
        """
        for stage_index, optimizer in self._optimizers.items():
            stage_state = state_dict[f"stage_{stage_index}"]
            placeholders = set(state_dict["placeholders"][f"stage_{stage_index}"])
            state = {int(key): value for key, value in stage_state["state"].items() if int(key) not in placeholders}
            optimizer.load_state_dict({**stage_state, "state": state})

    def step(self) -> None:
        with record_function("Optimizer Step"):
            for stage_index, optimizer in self._optimizers.items():
                with fork_rng_child("optimizer_step", stage_index):
                    optimizer.step()

    def zero_grad(self) -> None:
        for optimizer in self._optimizers.values():
            optimizer.zero_grad()

    def offload(self, ctx: OffloadContext) -> None:
        """Releases the GPU memory of the optimizer state, moving its tensors to host memory.

        Each tensor in ``optimizer.state`` keeps its identity, including ``DTensor`` wrappers. Only its
        local storage moves to host memory. The state dict keys and the tensors held by the optimizer
        stay valid.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the optimizer state is already offloaded.
        """
        if self._offload_mirror is not None:
            raise RuntimeError("PipelinedOptimizer is already offloaded.")

        mirror: dict[tuple[int, int, str], OffloadedTensor] = {}
        for optimizer_index, optimizer in enumerate(self._optimizers.values()):
            for param, param_state in optimizer.state.items():
                for key, value in param_state.items():
                    if not torch.is_tensor(value):
                        continue
                    mirror[optimizer_index, id(param), key] = offload_tensor(value, pin_memory=ctx.pin_memory)

        # Drain the pending non-blocking device-to-host copies before the device storage is released.
        torch.cuda.synchronize(ctx.device)
        self._offload_mirror = mirror

    def onload(self, ctx: OnloadContext) -> None:
        """Moves the optimizer state released by ``offload`` back to GPU memory.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the optimizer state is not offloaded.
        """
        if self._offload_mirror is None:
            raise RuntimeError("PipelinedOptimizer is not offloaded.")

        device = ctx.device
        for optimizer_index, optimizer in enumerate(self._optimizers.values()):
            for param, param_state in optimizer.state.items():
                for key, value in param_state.items():
                    if not torch.is_tensor(value):
                        continue
                    offloaded = self._offload_mirror[optimizer_index, id(param), key]
                    onload_tensor(value, offloaded, device=device)

        # Drain pending host-to-device copies before the host mirror buffers are released.
        torch.cuda.synchronize(device)
        self._offload_mirror = None

    def is_offloaded(self) -> bool:
        """Reports whether the optimizer state is currently in host memory.

        Returns:
            ``True`` if the state is offloaded, ``False`` otherwise.
        """
        return self._offload_mirror is not None
