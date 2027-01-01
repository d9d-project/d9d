import dataclasses
import itertools
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn
from torch.distributed.checkpoint.stateful import Stateful

from d9d.dist_context import BASE_DOMAIN, BaseDim, DistributedContext
from d9d.model_state.io import load_model_state
from d9d.nn import ModuleLateInit
from d9d.offload import Offloadable, OffloadContext, OffloadedTensor, OnloadContext, offload_tensor, onload_tensor
from d9d.pipelining.api import PipelineStageInfo
from d9d.pipelining.factory import PipelineScheduleInfo, build_program_builder, build_schedule
from d9d.rng import fork_rng_child

from ..config import ModelStageFactoryConfig, PipeliningConfig
from ..control import InitializeModelStageContext, ModelProvider, ParallelizeModelStageContext

StatefulPredicate = Callable[[str, torch.Tensor], bool]
"""Determines if a specific parameter or buffer should be included in the state dictionary."""


def _stateful_predicate_requires_grad(key: str, value: torch.Tensor) -> bool:
    """Allows saving only tensors that require gradients.

    Returns:
        ``True`` if the tensor requires gradients, otherwise ``False``.
    """
    return value.requires_grad


def _stateful_predicate_always(key: str, value: torch.Tensor) -> bool:
    """Always allows saving.

    Returns:
        Always ``True``.
    """
    return True


class TrackedModules(Stateful, Offloadable):
    """Wrapper of the model stages of a rank that manages their state for distributed checkpointing.

    It implements the PyTorch Distributed ``Stateful`` protocol over all pipeline stages of the current
    rank. State keys hold the global index of each stage, so they are unique across ranks.
    """

    def __init__(
        self, dist_context: DistributedContext, modules: dict[int, nn.Module], stateful_predicate: StatefulPredicate
    ):
        """Constructs the ``TrackedModules`` object.

        Args:
            dist_context: The distributed context.
            modules: The model stages held by the current rank, keyed by the global index of their pipeline stage.
            stateful_predicate: Selects the parameters and buffers stored in the state dict.
        """
        self._dist_context = dist_context
        self._modules = modules
        self._stateful_predicate = stateful_predicate
        self._offload_mirror: dict[int, OffloadedTensor] | None = None

    @property
    def modules(self) -> dict[int, nn.Module]:
        """The model stages held by the current rank, keyed by the global index of their pipeline stage."""
        return self._modules

    def _tensors(self) -> Iterator[torch.Tensor]:
        """Yields every parameter and buffer (persistent and non-persistent) of all tracked modules.

        Returns:
            An iterator over all tensors in the tracked modules.
        """
        return itertools.chain.from_iterable(
            itertools.chain(module.parameters(), module.buffers()) for module in self._modules.values()
        )

    def offload(self, ctx: OffloadContext) -> None:
        """Releases the GPU memory of all model parameters and buffers, moving them to host memory.

        Each tensor's local storage is swapped in place for a host copy. The parameter and buffer
        objects, including ``DTensor`` wrappers, are kept. So optimizer state keys, gradient hooks and
        external references (e.g. a frozen reference model held by a task) stay valid.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the modules are already offloaded.
        """
        if self._offload_mirror is not None:
            raise RuntimeError("TrackedModules is already offloaded.")

        mirror: dict[int, OffloadedTensor] = {}
        for tensor in self._tensors():
            mirror[id(tensor)] = offload_tensor(tensor, pin_memory=ctx.pin_memory)

        # Drain the pending non-blocking device-to-host copies before the device storage is released.
        torch.cuda.synchronize(ctx.device)
        self._offload_mirror = mirror

    def onload(self, ctx: OnloadContext) -> None:
        """Restores all model parameters and buffers released by ``offload`` to the GPU.

        Args:
            ctx: Context for this operation.

        Raises:
            RuntimeError: If the modules are not offloaded.
        """
        if self._offload_mirror is None:
            raise RuntimeError("TrackedModules is not offloaded.")

        device = ctx.device
        for tensor in self._tensors():
            onload_tensor(tensor, self._offload_mirror[id(tensor)], device=device)

        # Drain pending host-to-device copies before the host mirror buffers are released.
        torch.cuda.synchronize(device)
        self._offload_mirror = None

    def is_offloaded(self) -> bool:
        """Reports whether the model parameters and buffers are offloaded to host memory.

        Returns:
            ``True`` if the model is offloaded, otherwise ``False``.
        """
        return self._offload_mirror is not None

    def _whitelisted_params(self, module: nn.Module) -> set[str]:
        allow_saving = set()
        for param_name, param in itertools.chain(module.named_parameters(), module.named_buffers()):
            if self._stateful_predicate(param_name, param):
                allow_saving.add(param_name)
        return allow_saving

    def _state_dict_stage(self, module: nn.Module) -> dict[str, Any]:
        whitelist = self._whitelisted_params(module)
        result = {k: v for k, v in module.state_dict().items() if k in whitelist}
        return result

    def state_dict(self) -> dict[str, Any]:
        """Generates the state dictionary for all tracked modules.

        The keys hold the global index of the pipeline stage, e.g. ``stage_0``, not the pipeline rank that holds it.
        Only parameters and buffers accepted by ``stateful_predicate`` are included.

        Returns:
            A dictionary containing the states of all managed modules.
        """
        return {f"stage_{stage_index}": self._state_dict_stage(module) for stage_index, module in self._modules.items()}

    def _load_state_dict_stage(self, module: nn.Module, state_dict: dict[str, Any]):
        whitelist = self._whitelisted_params(module)

        loading_result = module.load_state_dict(state_dict, strict=False)
        missing_keys = set(loading_result.missing_keys)
        extra_keys = set(loading_result.unexpected_keys)

        if len(whitelist.intersection(missing_keys)) > 0:
            raise ValueError(f"The state dict is missing keys ({whitelist.intersection(missing_keys)}).")
        if len(extra_keys) > 0:
            raise ValueError(f"The state dict has unexpected keys ({extra_keys}).")

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Loads the state dictionary into the tracked modules.

        Args:
            state_dict: The state dictionary to load. Must contain the keys of the stages held by this instance.

        Raises:
            ValueError: If keys accepted by ``stateful_predicate`` are missing or unexpected keys are present.
        """
        for stage_index, module in self._modules.items():
            self._load_state_dict_stage(module, state_dict[f"stage_{stage_index}"])


@dataclasses.dataclass(frozen=True, slots=True)
class _TensorPath:
    """The place of a parameter or a buffer in a model.

    Attributes:
        path: The path of the tensor in the model. The parallelization can replace a module by another one that holds
            the same tensor, so a path stays valid where a module does not.
        is_buffer: Whether the tensor is a buffer here rather than a parameter.
    """

    path: str
    is_buffer: bool

    def get(self, model: nn.Module) -> torch.Tensor:
        """Returns the tensor at the path."""
        return model.get_buffer(self.path) if self.is_buffer else model.get_parameter(self.path)

    def set(self, model: nn.Module, tensor: torch.Tensor):
        """Puts a tensor at the path."""
        module_path, _, name = self.path.rpartition(".")
        # nn.Module.__setattr__() replaces a registered parameter or buffer and keeps the persistence of a buffer.
        setattr(model.get_submodule(module_path), name, tensor)


@dataclasses.dataclass(frozen=True, slots=True)
class _Tie:
    """A tensor that several modules hold.

    Attributes:
        places: The places of the tensor in the model.
    """

    places: tuple[_TensorPath, ...]

    def tensors(self, model: nn.Module) -> list[torch.Tensor]:
        """Returns the tensor at each place."""
        return [place.get(model) for place in self.places]

    def restore(self, model: nn.Module):
        """Puts the tensor of the first place at the other places."""
        shared = self.places[0].get(model)
        for place in self.places[1:]:
            place.set(model, shared)


def _ties(model: nn.Module) -> list[_Tie]:
    """Returns each tensor that several modules hold."""
    places: dict[int, list[_TensorPath]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        places.setdefault(id(parameter), []).append(_TensorPath(name, is_buffer=False))
    for name, buffer in model.named_buffers(remove_duplicate=False):
        places.setdefault(id(buffer), []).append(_TensorPath(name, is_buffer=True))
    return [_Tie(tuple(tensor_places)) for tensor_places in places.values() if len(tensor_places) > 1]


def _require_ties(model: nn.Module, ties: list[_Tie]):
    """Checks that every path of each tie still leads to one tensor.

    Args:
        model: The model.
        ties: The ties of the model before the parallelization.

    Raises:
        ValueError: If the paths of a tie lead to different tensors.
    """
    for tie in ties:
        tensors = tie.tensors(model)
        if any(tensor is not tensors[0] for tensor in tensors):
            paths = [place.path for place in tie.places]
            raise ValueError(
                f"parallelize_model_stage() split the tied tensor ({paths[0]}) into separate tensors in "
                f"({paths}). Parallelize the modules that hold it in one call on a module that contains all "
                "of them, e.g. parallelize_fsdp(), parallelize_hsdp() or parallelize_replicate()."
            )


def _materialize(model: nn.Module, device: torch.device, ties: list[_Tie]):
    """Moves the model to a device with uninitialized storage, like ``nn.Module.to_empty()``.

    The ties and the gradient dtypes of the parameters stay.

    Args:
        model: The model to move.
        device: The device to allocate the parameters and buffers on.
        ties: The ties of the model, which ``to_empty()`` breaks.
    """
    # to_empty() replaces the tensors of each module on its own, so it unties a tensor that several modules hold. It
    # also resets the gradient dtype of each parameter to its dtype.
    grad_dtypes = {name: param.grad_dtype for name, param in model.named_parameters()}
    model.to_empty(device=device)
    for tie in ties:
        tie.restore(model)
    for name, grad_dtype in grad_dtypes.items():
        model.get_parameter(name).grad_dtype = grad_dtype


class ModelStageFactory:
    """Factory that creates, initializes and parallelizes model stages.

    It drives the ``ModelProvider`` to:

    1.  Initialize models on the meta device.
    2.  Place the parameters for horizontal parallelism (DP, FSDP, HSDP, etc.).
    3.  Materialize weights on the target device.
    4.  Load the initial model state from a checkpoint.
    """

    def __init__(
        self,
        model_provider: ModelProvider,
        dist_context: DistributedContext,
        config_model: ModelStageFactoryConfig,
        config_pipelining: PipeliningConfig,
        grad_dtype: torch.dtype | None,
    ):
        """Constructs the ``ModelStageFactory`` object.

        Args:
            model_provider: The provider that builds and parallelizes each model stage.
            dist_context: The distributed context.
            config_model: The model initialization configuration.
            config_pipelining: The pipeline parallelism configuration.
            grad_dtype: The dtype of the gradients of the parameters, or ``None`` to keep the gradient dtype of each
                parameter.
        """
        self._model_provider = model_provider
        self._dist_context = dist_context
        self._config_model = config_model
        self._config_pipelining = config_pipelining
        self._grad_dtype = grad_dtype

    def _build_model_stage(self, stage: PipelineStageInfo) -> nn.Module:
        stage_index = stage.current_stage

        # Build on the meta device, so no memory is allocated yet.
        with fork_rng_child("initialize_model_stage", stage_index), torch.device("meta"):
            factored = self._model_provider.initialize_model_stage(
                InitializeModelStageContext(
                    dist_context=self._dist_context,
                    stage=stage,
                )
            )

        model = factored.model

        if not isinstance(model, ModuleLateInit) or not isinstance(model, nn.Module):
            raise ValueError(
                f"Model stage ({type(model).__name__}) must be an nn.Module that implements ModuleLateInit."
            )

        # Before the parallelization, which replaces the tensors and can untie them.
        ties = _ties(model)
        if self._dist_context.is_distributed:
            with fork_rng_child("parallelize_model_stage", stage_index):
                self._model_provider.parallelize_model_stage(
                    ParallelizeModelStageContext(model=model, stage=stage, dist_context=self._dist_context)
                )
            _require_ties(model, ties)

        _materialize(model, self._dist_context.current_device, ties)

        # to_empty allocates uninitialized storage, so initialize the parameters.
        with torch.no_grad(), fork_rng_child("reset_parameters", stage_index):
            model.reset_parameters()

        if self._config_model.source_checkpoint:
            load_model_state(
                src_dir=self._config_model.source_checkpoint,
                model=model,
                mapper=factored.state_mapper,
                device=str(self._dist_context.current_device),
                position=self._dist_context.local_rank,  # Progress bar is displayed once per rank inside this node
            )

        model.train()

        if self._grad_dtype is not None:
            # The runtime reads the gradient dtype when it binds. Frozen parameters get it too, because a handler of
            # the stages-ready event can unfreeze them before the bind.
            for param in model.parameters():
                param.grad_dtype = self._grad_dtype

        return model

    def build_pipeline_and_modules(self) -> tuple[PipelineScheduleInfo, TrackedModules]:
        """Builds the pipeline schedule and the model stages.

        Returns:
            A tuple of the pipeline schedule info and the ``TrackedModules`` that wrap the model stages.
        """
        if self._config_model.checkpoint_only_trainable_parameters:
            stateful_predicate = _stateful_predicate_requires_grad
        else:
            stateful_predicate = _stateful_predicate_always

        pp_mesh = self._dist_context.mesh_for(BASE_DOMAIN)[BaseDim.PP] if self._dist_context.is_distributed else None
        schedule, modules = build_schedule(
            pp_mesh=pp_mesh,
            program_builder=build_program_builder(self._config_pipelining.schedule),
            model_provider=self._build_model_stage,
        )

        return schedule, TrackedModules(self._dist_context, modules, stateful_predicate)
