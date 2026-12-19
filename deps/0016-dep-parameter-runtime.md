---
DEP: 0016
Title: Parameter Runtime
Author: Maxim Manushin @maloimushiy & Maksim Afanasev @mrapplexz
Type: Feature
Implemented: #151, #210
---

# DEP-0016: Parameter Runtime

## Abstract

d9d runs data parallelism with hooks that observe module calls or the gradients of single parameters. The hooks cannot see the schedule, which knows the microbatches, the split of the backward pass and the passes that overlap.

This DEP adds the parameter runtime, which the schedule drives region by region. A region is a part of a pass that needs the parameters of one parameter group. One runtime serves replicate parallelism, FSDP and HSDP, and the `parallelize_*` functions only place the parameters.

## Motivation

*   **Gathers repeat per microbatch**: FSDP2 gathers a module before each forward call and frees it after. So every microbatch gathers every layer again, unless the whole stage stays gathered.
*   **Split backward**: FSDP2 reduces when autograd computes the input gradients of a module. Zero Bubble schedules compute the weight gradients later.
*   **Overlapping passes**: Two-batch overlap alternates the regions of two microbatches to hide the all-to-all of expert parallelism. Such passes must share the gathered weights and the gradient reductions.
*   **Small collectives**: FSDP2 issues collectives per `fully_shard` unit, and Qwen3 Dense makes four units per layer, two of them norms. In a three-node profile, these collectives lost inter-node bandwidth.
*   **Two mechanisms**: Replicate parallelism uses `ToLocalParallel` and the `GradientSynchronizer`, FSDP uses FSDP2, and HSDP uses both. Each has its own stream ordering and memory behavior.

## Design Proposal

### The Runtime

This DEP introduces these entities in `d9d.parallel.runtime`:

```python
class ParameterRuntime:
    def __init__(self, gather_dims: Collection[str], gradients: GradientBuckets | None):
        """``gather_dims`` are the mesh dimensions of data parallelism. ``None`` gradients only gather weights."""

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


class ModuleBinding:
    def start_forward(self) -> ForwardPass: ...
    def start_backward(self, kind: BackwardKind) -> BackwardPass: ...


class ForwardPass:
    def enter(self, root: nn.Module | None) -> Region: ...
    def finish(self, error: BaseException | None = None): ...


class BackwardPass:
    def enter(self) -> Region: ...


class Region:
    @property
    def parameters(self) -> tuple[nn.Parameter, ...]: ...
    def exit(self, error: BaseException | None = None): ...


class BackwardKind(StrEnum):
    inputs = "inputs"
    intermediate = "intermediate"
    final = "final"
```

`register()` takes a module, e.g. a pipeline stage, and the roots of its parameter groups, e.g. the decoder layers. A group holds the parameters of its root and its descendants, except those of other roots. The module is the root of the group with the rest.

The caller runs each region between `enter()` and `exit()`, and the runtime installs no hooks. The first forward pass records the order of the groups, and later passes prefetch along it. A backward pass runs the regions in reverse.

### Placements and Buckets

The placement alone does not tell whether data parallelism owns a dimension: the runtime must not gather a `Shard(0)` of tensor parallelism. So `gather_dims` names the dimensions of data parallelism:

*   **`Shard(0)` in `gather_dims`**: Gathered before each region and reduce-scattered after the backward passes.
*   **`Replicate`**: Summed across replicas after the final backward pass. So a `Replicate` dimension must belong to data parallelism.
*   **Other `Shard`**: Left to the layer, which computes with its local shard, e.g. the experts.

Regions compute with plain tensors, never with `DTensor`s. One collective serves a bucket of parameters. A gathered bucket holds the parameters of the same parameter groups. A local bucket holds trainable parameters without a gather, up to `local_size_mib`.

Each parameter has a sharded `nn.Parameter`, which modules, optimizers and checkpoints see, and an unsharded one, which regions compute with. The runtime frees the gathered weights with `untyped_storage().resize_(0)`, so the views that autograd saved stay valid. Each running pass holds the weights of at most two groups, without host synchronization.

### Backward Passes

The schedule knows the last pass of a step, so it passes the kind:

*   **`inputs`**: The pass writes no weight gradients, e.g. the input pass of a split backward pass.
*   **`intermediate`**: The pass reduce-scatters the gradients of the gathered buckets.
*   **`final`**: The last pass also sums every bucket across replicas.

The gradient of a sharded parameter views the gradient shard of its bucket, so the optimizer acts on it in place. Post-accumulate-grad hooks run once per step in `wait()`.

### Concurrent Passes

Several passes of a module can run at the same time, and their regions can overlap in any way. They share the module by counting. A gather runs only if no pass holds the weights. The passes that write a bucket at the same time reduce it once, after the last of them.

### Rules

*   **Graph**: The caller must cut the autograd graph at each region boundary and run each backward computation inside its region.
*   **Order**: Every microbatch must repeat the recorded order and enter every group. All ranks that share a process group must enter and exit regions in the same order.
*   **Final**: A final pass must exit its last region of a bucket after the other writers of the bucket entered theirs.
*   **Errors**: A region must exit also when it raises, with the error. A failed backward pass makes `wait()` raise until `zero_grad()`.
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

`forward_steps()` is a native coroutine, and the executor advances it from one `ForwardBoundary` to the next. A model delegates `forward()` to `run_steps()`, so it defines its computation once. The `prefetch` hint names the group after the next one, and the runtime does not use it yet. A resumable forward follows these rules:

*   **Modules**: `enter()` and `call()` take a marked module or the stage root. A region must read only the parameters of its group.
*   **State**: The state of a boundary must hold every differentiable value computed since the previous boundary that later code reads or returns. The code must use the returned state in place of the passed one. `call()` returns no state for its arguments, so code must not read such an argument after the call.
*   **Finish**: A region that `enter()` opened must finish before `call()`. The open region finishes when the outer `forward_steps()` returns.
*   **Contexts**: Grad mode, inference mode and autocast belong to the thread, so their contexts must not span a boundary.

### Stage Execution

The loop registers the modules from `parameter_group_roots()` as the group roots of a stage. A stage without `forward_steps()` is one group, so it must have no marked modules.

The stage drives `forward_steps()` from boundary to boundary. At each boundary, it exits the open region and enters the next group. Every differentiable tensor of the state becomes a new leaf, so each region gets its own graph. Code outside every region, e.g. between two regions, reads no parameters, so its part of the graph runs backward next to the regions around it. The backward pass of a region starts from the gradients of its outputs. The gradients of its inputs go to the regions that produced them.

`compute_loss()` runs outside every region, so it must not read parameters. A split backward pass runs its input part region by region and keeps the weight part of each region for the weight action. `Region.parameters` gives the input part the unsharded weights of its region.

### The Pipeline Program

The forward compute action runs a `ForwardPass`. A full backward or weight action runs a `BackwardPass`. Its kind is `final` if no later action of the stage writes weight gradients, else `intermediate`. An input backward action runs one of the kind `inputs`. `PipelineProgramCache` decides the kinds, and the runtime raises if a bucket gets no final reduction or a write after it.

`PipelineSchedule.step()` gets one more argument, the bindings of the stages: `bindings: Mapping[int, ModuleBinding]`. They are an argument of the step, because the loop binds again after each wake.

### The Loop

*   **Runtime**: Both loops build a runtime with `DATA_SHARD_DIMS`, a new constant of `d9d.dist_context` with `DenseDim.DP_CP_SHARD`. Inference passes no `GradientBuckets`.
*   **Binding**: A new component, `ParameterBinding`, binds the runtime at its install and after a wake, and closes it before a sleep.
*   **Configuration**: `gradient_manager.bucket_size_mib` sets `local_size_mib`.
*   **Parallelization**: `parallelize_replicate()`, `parallelize_fsdp()` and `parallelize_hsdp()` only place the parameters as `DTensor`s, through the new `distribute_parameters()` of `d9d.parallel`. They reject a shard dimension outside `DATA_SHARD_DIMS`, which the runtime would leave to the layer.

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


runtime = ParameterRuntime(gather_dims=DATA_SHARD_DIMS, gradients=GradientBuckets(local_size_mib=32))
runtime.register(model, parameter_group_roots(model))

with runtime.bind() as bound:
    for batch in batches:
        schedule.step(batch.inputs, batch.shared, handler, {0: bound.module(model)})
        bound.wait()
        bound.scale_grads(1 / batch.loss_weight)
        optimizer.step()
        bound.zero_grad()
```

## Backward Compatibility

*   **Configs**: `gradient_manager.bucket_size_mb` becomes `bucket_size_mib`.
*   **Parallelizers**: The `fully_shard()` options, e.g. `mp_policy`, are gone, and the modules are no longer `FSDPModule`s. FSDP and HSDP reject a shard dimension outside `DATA_SHARD_DIMS`. A placed module computes with plain tensors only inside the regions of the runtime.
*   **Hooks**: A post-accumulate-grad hook runs once per step. The forward hooks of resumable modules do not run.
*   **Model code**: Layers compute with plain tensors, and `compute_loss()` must not read parameters. A stage without `forward_steps()` must have no marked modules.
*   **Schedules**: `PipelineSchedule.step()` takes the bindings of the stages.
*   **Optimizers**: `OptimizerProtocol` loses `zero_grad()`, because only the runtime zeroes the gradients.
*   **Removed**: `d9d.parallel.grad_sync`, `ToLocalParallel` and `GradientManager.set_required_accumulations()`.

Checkpoints keep their format, because every rank still saves the local shards of its `DTensor` parameters.

## Alternatives Considered

### FSDP2 and Gradient Hooks

FSDP2 observes module calls, and PyTorch DDP and the `GradientSynchronizer` observe gradient accumulation. They do not see the passes, so they cannot share weights across microbatches or delay a reduction. Steering FSDP2 from the schedule, as PyTorch pipelining does, keeps the collectives per `fully_shard` unit and replicate parallelism separate.

### One Graph per Microbatch

FSDP2 keeps one autograd graph per microbatch and gathers in pre-backward hooks. Then the backward pass of a microbatch is one call of autograd. The schedule cannot run another pass between its regions, as two-batch overlap needs.

### A Reduce Action in the Program

PyTorch pipelining adds a `REDUCE_GRAD` action after the backward actions of a stage. It starts the sum across replicas only after the whole pass. With `BackwardKind.final`, each bucket starts its sum after its last region.

### Regions as Context Managers

`with` blocks in one frame must nest, but two-batch overlap interleaves the regions of two passes in one frame. So `Region.exit()` takes the error, and `BoundParameters.close()` releases the regions that a failure left open.

### An Inferred Gather Dimension

A runtime could gather along any `Shard(0)` dimension, also a tensor-parallel one. The explicit `gather_dims` leave every other `Shard` to its layer.

## Deferred Work

*   **Windows**: Several microbatches region by region gather each group once, but keep all their activations. They need compute contexts that regions can enter again.
*   **Overlapping schedules**: The runtime supports two-batch overlap and overlapping forward and backward passes. The program needs actions for them.
*   **Mixed precision**: A compute dtype per parameter, with the master weights in the parameter.
*   **Fewer gathers**: A weight pass that skips the gather, a prefetch across passes, and the `prefetch` hint of a boundary for the first pass.
*   **Process groups**: A separate process group for the reduce-scatters, and one all-reduce across all replica dimensions. Both must come from `DistributedContext`.
*   **Tensor parallelism**: Gathers together with other shard dimensions, and a reduction for parameters that tensor parallelism replicates.
*   **Memory budget**: Keeping some buckets gathered between passes, which needs the peak memory of a region.
*   **Validation of the state**: A walk of the region graphs on the first pass, which catches values that skip the state of a boundary.
*   **Unused parameters**: `None` gradients for parameters that no rank used, which needs a host synchronization.
*   **Dynamic order, cross-stage ties and CPU offload**: Each needs its own contract.
