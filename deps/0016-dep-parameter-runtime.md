---
DEP: 0016
Title: Parameter Runtime
Author: Maxim Manushin @maloimushiy & Maksim Afanasev @mrapplexz
Type: Feature
Implemented: #151, #210
---

# DEP-0016: Parameter Runtime

## Abstract

d9d ran data parallelism as wrappers around modules. FSDP2 and the replicate path gather and reduce in the hooks of module calls, so the module call decides when the parameters move. This makes data parallelism hard to combine with other parallelisms: with schedules that split or interleave passes, and with layers that shard their own parameters.

This DEP replaces the wrappers with placements and one parameter runtime. A strategy only places the parameters as `DTensor`s. For each mesh dimension, it states what the module computes with and what its gradient is. The schedule drives the runtime, so the runtime gathers and reduces when the schedule decides, next to the shards of the layer.

## Motivation

*   **Hooks on the module call**: `fully_shard()` swaps the class of a module and gathers and reduces in hooks of its forward and backward pass. `ToLocalParallel` of the replicate path also swaps classes in forward hooks. So a module computes with plain tensors only inside its own call.
*   **Split backward**: FSDP2 reduce-scatters when the backward pass reaches the inputs of the module. In a Zero Bubble schedule, the input pass reaches them before the weight pass computes the weight gradients.
*   **Interleaved passes**: FSDP2 keeps one state per unit and reshards without counting the users of the weights. A pass that interleaves with another one, as in two-batch overlap, can free the weights that the other pass still uses.
*   **Layers that place their own parameters**: Each parallelizer placed its module over its own mesh. So `parallelize_expert_parallel()` replicated the router and the shared expert over the expert mesh, outside the FSDP of the dense layers.
*   **Sums inferred from placements**: The gradient synchronizer summed each gradient over every `Replicate()` dimension. Under tensor parallelism without sequence parallelism, a replicated norm has the same gradient on every rank, and the sum multiplies it.
*   **Collectives set by the placement calls**: FSDP2 runs one collective per `fully_shard()` unit. The Qwen3 parallelizers placed the attention, the MLP and both norms of a layer separately, so each layer took four gathers.
*   **Two stacked mechanisms**: HSDP stacked the replicate path on FSDP2. The gradient synchronizer waited for writes from the FSDP2 streams and counted accumulations against the microbatch count that the loop announced.

## Design Proposal

### The Runtime

This DEP introduces these entities in `d9d.parallel.runtime`:

```python
class ParameterRuntime:
    def __init__(self, gradients: GradientBuckets | None):
        """``None`` gradients only gather weights."""

    def register(self, module: nn.Module, group_roots: Sequence[nn.Module]): ...
    def bind(self) -> BoundParameters: ...


@dataclasses.dataclass(frozen=True, slots=True)
class GradientBuckets:
    local_size_mib: int


class BoundParameters:
    """The parameters between ``bind()`` and ``close()``, and the gradients of a step. A context manager."""

    def module(self, module: nn.Module) -> ModuleBinding: ...
    def wait(self): ...
    def scale_grads(self, factor: torch.Tensor): ...
    def zero_grad(self): ...
    def close(self): ...
    @property
    def gradients_written(self) -> bool: ...


class ModuleBinding:
    def start_forward(self) -> ForwardPass: ...
    def start_backward(self, final: bool) -> BackwardPass: ...
    def start_backward_input(self) -> BackwardPass: ...


class ForwardPass:
    def enter(self, root: nn.Module | None) -> Region: ...
    def finish(self, error: BaseException | None = None): ...


class BackwardPass:
    def enter(self) -> Region: ...


class Region:
    @property
    def unsharded_parameters(self) -> tuple[nn.Parameter, ...]: ...
    def exit(self, error: BaseException | None = None): ...
```

`register()` takes a module, e.g. a pipeline stage, and the roots of its parameter groups, e.g. the decoder layers. A group holds the parameters of its root and its descendants, except those of other roots. The module is the root of the rest.

A region is a part of a pass that needs the parameters of one group. The caller runs each region between `enter()` and `exit()`, so the runtime installs no hooks. The first forward pass records the order of the groups, later passes prefetch along it, and a backward pass runs it in reverse.

Each parameter has a sharded `nn.Parameter`, which modules, optimizers and checkpoints see. Regions compute with an unsharded one, a plain tensor. One collective serves a bucket. A gathered bucket holds the parameters of the same groups, and a local bucket holds trainable parameters without a gather, up to `local_size_mib`. Each running pass holds the weights of at most two groups.

Several passes of a module can run at the same time, and their regions can overlap in any way. A gather runs only if no pass holds the weights. The passes that write a bucket at the same time reduce it once, after the last of them.

### Placements

The placement alone does not tell the runtime what to do. A `Shard(0)` of FSDP needs a gather, but a `Shard(0)` of the experts does not. A norm that tensor parallelism replicates needs a sum only under sequence parallelism. So this DEP introduces `distribute_parameters()` in `d9d.parallel`, which also takes region placements: the compute placements and the compute gradient placements of each mesh dimension.

```python
def distribute_parameters(
    module: nn.Module,
    mesh: DeviceMesh,
    placements: Sequence[Placement],
    *,
    compute_placements: Sequence[Placement],
    compute_grad_placements: Sequence[Placement],
):
    """Turns the parameters of a module into ``DTensor``s, once per parameter, so that ties stay."""
```

Inside a region, the module computes with `param.redistribute(mesh, compute_placements).to_local(grad_placements=compute_grad_placements)`. After the step, the gradient has the placements of the parameter. The runtime supports these combinations along a dimension:

*   **Gather**: `Shard(0)`, computed as `Replicate()` with a `Partial()` gradient. The runtime gathers before each region and reduce-scatters after each backward pass.
*   **Sum**: `Replicate()`, computed as `Replicate()` with a `Partial()` gradient. The runtime sums after the final backward pass.
*   **Keep**: The same placement in all three lists, e.g. the experts along `ExpertDim.EP_SHARD`. A `Replicate()` here is a replica that computes the same gradients, e.g. a norm under tensor parallelism without sequence parallelism.

A parameter has at most one gathered dimension, and it can keep shards along the others, e.g. FSDP over the experts. Gathering gives the tensor that the module computes with. DTensor nests the shards in mesh order. So a kept `Shard(0)` along a later dimension makes the gathered one store a `_StridedShard(0)`, as FSDP2 does. This layout holds only if dimension 0 divides by the product of the sizes of the kept `Shard(0)` dimensions, so `distribute_parameters()` requires it.

`distribute_parameters()` rejects other combinations, and `bind()` rejects a `DTensor` parameter without region placements. `distribute_parameters()` marks them on the modules by the name of the parameter, because `to_empty()` and `.to()` drop the attributes of a parameter.

The `parallelize_*` functions of data parallelism compute with `Replicate()` and `Partial()` gradients along every dimension of their mesh. Expert parallelism keeps the shard of the experts.

### Backward Passes

A pass of `start_backward()` writes weight gradients and reduce-scatters the gathered buckets. The caller passes `final=True` to the last such pass of the module in a step, e.g. the last action of each pipeline stage that writes weight gradients. That pass also sums every bucket across replicas. A pass of `start_backward_input()` writes no weight gradients, e.g. the input pass of a split backward pass.

The gradients of the sharded parameters view the gradient shards of their buckets, so the optimizer acts on them in place. Post-accumulate-grad hooks run once per step in `wait()`.

### Rules

*   **Graph**: The caller must cut the autograd graph at each region boundary and run each backward computation inside its region.
*   **Order**: Every microbatch must repeat the recorded order and enter every group. The ranks of a process group must enter and exit regions in the same order.
*   **Final**: A final pass must exit its last region of a bucket after the other writers of the bucket entered theirs. Otherwise, the runtime raises.
*   **Errors**: A region must exit with the error when it raises. A failed backward pass makes `wait()` raise until `zero_grad()`.
*   **Writes**: The sharded weights must change only while no pass runs, in place on the compute stream. Other code must not replace the gradients.

### Resumable Forwards

A model describes its regions with a resumable forward. This DEP introduces these entities in `d9d.pipelining.api`:

```python
def mark_parameter_group(module: TModule) -> TModule:
    """Makes a module the root of its own parameter group, without a wrapper and with the same parameter names."""


def parameter_group_roots(module: nn.Module) -> list[nn.Module]:
    """Returns the modules inside ``module`` that ``mark_parameter_group()`` marked."""


class ModuleSupportsResumableForward(Protocol[TParams, TOutput_co]):
    async def forward_steps(self, steps: ForwardSteps, *args: TParams.args, **kwargs: TParams.kwargs) -> TOutput_co:
        """Runs the forward pass and suspends at the boundaries of ``steps``."""


class ForwardSteps:
    """The boundaries of one call of a resumable forward."""

    async def enter(self, module: nn.Module, state: TState, *, prefetch: nn.Module | None = None) -> TState:
        """Finishes the open region and requests the parameter group of ``module``."""

    async def finish(self, state: TState) -> TState:
        """Finishes the open region without entering another one."""

    async def call(self, module: nn.Module, *args: Any, **kwargs: Any) -> Any:
        """Runs a module in a region of its group, or a resumable module with these boundaries."""


@dataclasses.dataclass(frozen=True, slots=True)
class ForwardBoundary(Generic[TState]):
    """The event that ``forward_steps()`` yields to its executor at a boundary."""

    module: nn.Module | None
    state: TState
    prefetch: nn.Module | None = None


def run_steps(module: ModuleSupportsResumableForward[TParams, TOutput], *args, **kwargs) -> TOutput:
    """Runs a resumable forward eagerly, with the ordinary autograd graph and without parameter management."""
```

The executor advances `forward_steps()` from one `ForwardBoundary` to the next. `forward()` delegates to `run_steps()`, so a model defines its computation once. The `prefetch` hint names the group after the next one, and the runtime does not use it yet. A resumable forward follows these rules:

*   **Modules**: `enter()` and `call()` take a marked module or the stage root. A region must read only the parameters of its group.
*   **State**: The state of a boundary must hold every differentiable value computed since the previous boundary that later code reads or returns. The code must go on with the returned state. `call()` returns no state for its arguments, so code must not read an argument computed since the previous boundary after the call.
*   **Finish**: A region from `enter()` must finish before `call()`. The open region finishes when the outer `forward_steps()` returns.
*   **Contexts**: Grad mode, inference mode and autocast belong to the thread, so their contexts must not span a boundary.

### Stages

The loop registers the modules from `parameter_group_roots()` as the group roots of a stage. A stage without `forward_steps()` is one group, so it must have no marked modules.

At each boundary, the stage exits the open region and enters the next one. Every differentiable tensor of the state becomes a new leaf, so each region gets its own graph. Code between regions, including `compute_loss()`, must read no parameters. The outputs of the stage are leaves, so `compute_loss()` must not change them in place. The shared inputs must not require gradients.

The forward action runs a `ForwardPass`. A full backward or weight action runs a pass of `start_backward()`, final if no later action of the stage writes weight gradients. An input action runs a pass of `start_backward_input()`, with the weights from `Region.unsharded_parameters`. The input action keeps the weight part of each region for the weight action. On the first stage, which sends no input gradients, the input action runs nothing and the weight action runs the whole backward pass. `PipelineSchedule.step()` takes the `BoundParameters`, because the loop binds again after each wake.

### The Loop

This DEP also introduces these entities:

```python
# d9d.loop.config
class GradientsConfig(BaseModel):
    """Configuration for the gradients of the model."""

    dtype: DtypeName | None = None
    local_bucket_size_mib: int = 32


# d9d.loop.component
class ParameterBinding(Offloadable):
    """The component that holds the bound parameters of the model stages of a loop while it is installed."""

    def __init__(self, runtime: ParameterRuntime): ...
    def install(self) -> ContextManager[None]: ...
    @property
    def bound(self) -> BoundParameters: ...
    def require_between_steps(self): ...
```

*   **Runtime**: Both loops register the built stages with a runtime. Inference passes no `GradientBuckets`.
*   **Parallelization**: `parallelize_replicate()`, `parallelize_fsdp()` and `parallelize_hsdp()` only place the parameters, through `distribute_parameters()`.
*   **Binding**: `ParameterBinding` binds the runtime at its install and after a wake, and closes it before a sleep. It refuses a sleep while a step holds gradients.
*   **Configuration**: The section `gradients` holds `dtype` and `local_bucket_size_mib`. `ModelStageFactory` sets the gradient dtype of the parameters, also of the frozen ones.

## Usage

```python
class MLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.first = mark_parameter_group(nn.Linear(width, width))
        self.second = mark_parameter_group(nn.Linear(width, width))

    async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        hidden = await steps.call(self.first, inputs)
        return await steps.call(self.second, hidden)

    def forward(self, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        return run_steps(self, inputs, shared)


runtime = ParameterRuntime(gradients=GradientBuckets(local_size_mib=32))
runtime.register(model, parameter_group_roots(model))

with runtime.bind() as bound:
    for batch in batches:
        schedule.step(batch.inputs, batch.shared, handler, bound)
        bound.wait()
        bound.scale_grads(1 / batch.loss_weight)
        optimizer.step()
        bound.zero_grad()
```

## Backward Compatibility

*   **Configs**: `TrainerConfig.gradient_manager` (`GradientManagerConfig`) becomes `gradients` (`GradientsConfig`), with `dtype` for `grad_dtype` and `local_bucket_size_mib` for `bucket_size_mb`. The size limits only the local buckets.
*   **Parallelizers**: The `fully_shard()` options, e.g. `mp_policy`, are gone. A placed module is no `FSDPModule` and computes with plain tensors only inside regions. `parallelize_fsdp()` needs a mesh with one named dimension, and `parallelize_hsdp()` raises if `shard_dim` is not in the mesh.
*   **Placement**: Placing a parameter that is already a `DTensor` raises, e.g. `parallelize_replicate()` and then `parallelize_fsdp()`. `bind()` rejects a parameter that only `distribute_tensor()` placed. Building a model stage raises if `parallelize_model_stage()` splits a tied tensor, e.g. with a separate call per holder.
*   **Expert parallelism**: `parallelize_expert_parallel()` places only the experts. Place the router and the shared expert like other dense layers.
*   **Hooks**: A post-accumulate-grad hook runs once per step. The forward hooks of resumable modules do not run.
*   **Model code**: A stage that holds a d9d backbone needs `forward_steps()`. `compute_loss()` and the shared inputs follow [Stages](#stages). A module outside the stages cannot be placed for data parallelism yet.
*   **Schedules**: `PipelineSchedule.step()` takes the bound parameters. `ForwardSteps()` takes the root module and a required keyword-only `eager`.
*   **Optimizers**: `OptimizerProtocol` and `PipelinedOptimizer` lose `zero_grad()`, because only the runtime zeroes the gradients.
*   **Loop components**: `GradientManager` becomes `GradientAccumulator`, with `finish()` for `sync_and_scale()`, and the train state field becomes `gradient_accumulator`. `ModelStageFactory` takes a required `grad_dtype`. `TrainSleeper` and the task operators take the `ParameterBinding`, and `JobState` gets a `parameter_binding` field.
*   **Removed**: `d9d.parallel.grad_sync`, `d9d.parallel.style` with `ToLocalParallel`, and `GradientManager.set_required_accumulations()`.

Checkpoints keep their format, because every rank still saves the local shards of its `DTensor` parameters.

## Alternatives Considered

### FSDP2 and Gradient Hooks

FSDP2 observes module calls, and PyTorch DDP and the `GradientSynchronizer` observe gradient accumulation. They do not see the passes, so they cannot share weights across microbatches or delay a reduction. FSDP2 also keeps one autograd graph per microbatch, so no other pass can run between the regions of its backward pass. Steering FSDP2 from the schedule, as PyTorch pipelining does, keeps the collectives per `fully_shard` unit.

### A Reduce Action in the Program

PyTorch pipelining adds a `REDUCE_GRAD` action after the backward actions of a stage, so the sum starts after the whole pass. A final pass starts the sum of each bucket after its last region, so the sums overlap the rest of the pass.

### Regions as Context Managers

`with` blocks in one frame must nest, but two-batch overlap interleaves the regions of two passes in one frame. So `Region.exit()` takes the error, and `BoundParameters.close()` releases the regions that a failure left open.

### Owners of Mesh Dimensions

The runtime could gather and sum along the dimensions that a domain marks as data parallelism. But a sum along `TP` depends on the layer, e.g. on sequence parallelism.

### A Placement for Data Parallelism

A subclass of `Shard` could mark the shards of data parallelism. But `distribute_tensor()` returns plain `Shard` placements.

### Fewer Lists of Placements

One list of gradient placements would write a gather as `Partial()` along `Shard(0)`, which mixes the compute placement with its gradient. Compute placements alone cannot tell the two norms of tensor parallelism apart, because both compute with `Replicate()` along `TP`. PyTorch also keeps the gradient placement separate, in `to_local(grad_placements=...)`.

### Reductions in the Layer

A layer could sum the gradients of its replicated weights in its own backward pass. That takes one collective per layer and microbatch, outside the buckets, and the backward pass waits for each.

## Deferred Work

*   **Windows**: Several microbatches region by region gather each group once, but keep all their activations. They need compute contexts that regions can enter again.
*   **Overlapping schedules**: Program actions for two-batch overlap and overlapping passes, which the runtime already supports.
*   **Mixed precision**: A compute dtype per parameter, with the master weights in the parameter.
*   **Fewer gathers**: A weight pass without a gather, a prefetch across passes, and the `prefetch` hint of a boundary.
*   **Process groups**: A separate group for the reduce-scatters, and one all-reduce over all replica dimensions. Both must come from `DistributedContext`.
*   **Unreduced gradients**: `Partial()` gradients for a step, e.g. for an optimizer that reduces them. This is a policy of the step, so the runtime makes it, not the layer.
*   **Memory budget**: Buckets that stay gathered between passes, which needs the peak memory of a region.
*   **Validation of the state**: A check on the first pass for values that skip the state of a boundary. They give wrong input gradients silently if the weights of their region are frozen.
*   **Modules outside the stages**: Registering a placed module that is not a stage, e.g. a reference model.
*   **Unused parameters**: `None` gradients for parameters that no rank used, which needs a host synchronization.
*   **Dynamic order, cross-stage ties and CPU offload**: Each needs its own contract.
