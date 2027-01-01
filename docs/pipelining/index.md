# Pipeline Parallelism

## About

Pipeline parallelism splits a model into stages and places them on the ranks of the `pp` mesh dimension. Each rank builds only the stages it hosts. A schedule runs the microbatches of a step through the stages and exchanges stage outputs and gradients over P2P communication. d9d supports several schedules, from GPipe to DualPipeV, and runs them all on one execution engine.

## Shape Inference

A P2P receiver must know the shape of the incoming tensor to allocate its buffer. d9d asks your model to compute these shapes with a small protocol (`ModuleSupportsPipelining`). The model derives the shapes from the input arithmetically. d9d does not run a forward pass or trace the graph to find them.

Shapes can therefore change between steps, for example when the sequence length varies.

## Construction Consistency

A common pattern in distributed training is "instantiate, then delete": build the full model on a CPU or meta device, then cut it apart with `del model.layers[N:]`.

d9d rejects this pattern for three reasons:

1.  **Fragility**: A change to the model architecture requires a change to the external slicing script.
2.  **Leaky abstractions**: Forward methods fill up with checks like `if self.layer is not None`.
3.  **Invalid states**: The model object is half-built until it is sliced.

In d9d, models are **pipeline-aware**. Each pipeline rank builds only the stages it owns. The returned module is complete and valid right away.

## Making Models Compatible

### The Four I/O Roles

A pipelined model moves data across stage boundaries as four explicitly named, generic [PyTree](../pytree/index.md) types. Dataclasses are the recommended form.

| Role             | Meaning                                                     | Crosses P2P? |
|------------------|-------------------------------------------------------------|--------------|
| `PipelineInput`  | Input to the **first** stage (built by the task)            | no           |
| `StageTransfer`  | Payload between adjacent stages (out of *N* == in of *N+1*) | **yes**      |
| `PipelineOutput` | Output of the **last** stage (to the step handler)         | no           |
| `SharedInput`    | Value passed to **every** stage, rebuilt locally per rank   | no           |

Only `StageTransfer` crosses the network, so it is the only role that needs a `TensorSpec`.

### The Protocol

To use pipeline parallelism, your model implements `d9d.pipelining.api.ModuleSupportsPipelining[TPipelineInput, TStageTransfer, TSharedInput, TPipelineOutput]`:

*   **`forward(inputs, shared)`**: `inputs` is the `PipelineInput` on the first stage and the incoming `StageTransfer` on the other stages. It returns the outgoing `StageTransfer` on non-last stages and the `PipelineOutput` on the last stage. The stage knows its position from the `PipelineStageInfo` it gets at construction. It branches on `is_current_stage_first` and `is_current_stage_last` explicitly.
*   **`stage_transfer_spec(pipeline_input, boundary)`**: Returns a PyTree with the same structure as `StageTransfer`, with every tensor leaf replaced by a `TensorSpec`. The `boundary` (`StageBoundary.incoming` or `outgoing`) selects which stage edge to describe.

The `outgoing` transfer of stage *N* and the `incoming` transfer of stage *N+1* have the same dataclass type. So `pytree.tree_flatten` gives the same leaf order on both ends. Sender and receiver agree on the order by construction, and they need no handshake.

### Resumable Forwards

A resumable forward splits the forward pass of a stage at forward boundaries. The code from a boundary that enters a module to the next boundary is a region. It runs with the weights of one parameter group. Code after a boundary that enters no module runs outside every region. So an executor can gather the weights of one group at a time instead of the whole stage.

A group holds the parameters of a module marked with `mark_parameter_group()` and its descendants, except those of marked descendants. The other parameters belong to the group of the stage root. The mark adds no wrapper and keeps the parameter names, so checkpoints do not change.

To make a stage resumable, implement `forward_steps(steps, inputs, shared)` of `ModuleSupportsResumableForward` and delegate `forward()` to `run_steps()`. `run_steps()` runs the regions one after another, as an ordinary forward does. Mark the root module of each parameter group with `mark_parameter_group()` when you build the model:

```python
import torch
from torch import nn

from d9d.pipelining.api import ForwardSteps, mark_parameter_group, run_steps


class ResumableMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.first = mark_parameter_group(nn.Sequential(nn.Linear(width, width), nn.Tanh()))
        self.second = mark_parameter_group(nn.Linear(width, width))

    async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        hidden = await steps.call(self.first, inputs)
        return await steps.call(self.second, hidden)

    def forward(self, inputs: torch.Tensor, shared: None) -> torch.Tensor:
        return run_steps(self, inputs, shared)
```

`steps.call(module, ...)` runs a module in a region of its group. If the module is resumable too, `call()` runs its `forward_steps()` with the same `steps`, so its regions become regions of the caller. Under `run_steps()`, `call()` runs a resumable module through its `forward()` instead, so its module hooks run. A nested resumable module can take any arguments after `steps`. Only the stage root follows the `(inputs, shared)` contract of pipelining.

Code that reads parameters must run in a region of their group. Code that reads none can run between regions. To run your own code in a region, open it with `enter()`:

```python
async def forward_steps(self, steps: ForwardSteps, inputs: torch.Tensor, shared: None) -> torch.Tensor:
    inputs = await steps.enter(self.first, inputs)
    hidden = self.first(inputs)
    hidden = await steps.enter(self.second, hidden)
    return self.second(hidden) + inputs
```

A resumable forward follows these rules:

*   **Modules**: `enter()` takes a marked module or the stage root, and the region must read only the parameters of its group. `call()` takes the same modules, unless the module is resumable. Under the executor, `call()` raises for an ordinary module with marked descendants: a region holds one group.
*   **State**: The state of a boundary must hold every differentiable value computed since the previous boundary that later code reads or returns. Use the returned state in place of the passed one. A value that crossed an earlier boundary, such as `inputs` above, can stay in a local variable. Do not read an argument of `call()` after the call if it was computed since the previous boundary. `call()` returns no new state for its arguments. To read such an argument after the module, run the module after `enter()` instead of with `call()`.
*   **Finish**: If a region opened with `enter()` is still open, call `state = await steps.finish(state)` before `call()`. When a `forward_steps()` that the executor or `call()` started returns, its open region finishes. A helper coroutine that you await directly does not finish it.
*   **Steps**: Do not keep `steps` after `forward_steps()` returns.
*   **Contexts**: Grad mode, inference mode and autocast belong to the thread. Open and close their contexts between two boundaries.
*   **In place**: Do not change the inputs of the stage or a tensor that crossed a boundary in place. Each of them starts the autograd graph of a region.
*   **Loss**: `compute_loss()` must not read parameters, because it runs outside every region. It must not change the outputs of the stage in place, because they are leaves of the autograd graph.
*   **Shared inputs**: The shared inputs must not require gradients. Any region can read them, but they get no leaf in the graph of a region.
*   **Marks**: A stage without `forward_steps()` runs as one region. It must have no marked modules. The d9d backbones, e.g. `Qwen3DenseModel`, mark their layers, so a stage that holds one implements `forward_steps()` and runs it with `steps.call()`.

The schedule runs the regions of each stage with the [parameter runtime](../parallel/runtime_internals.md), see [Pipelining Internals](./internals.md). The runtime does not use the `prefetch` hint yet. It prefetches in the order of the first forward pass.

### Example

Below is a skeleton of a Transformer-like model that supports d9d pipelining.

```python
import dataclasses
import torch
from torch import nn
from d9d.pipelining.api import (
    ModuleSupportsPipelining,
    PipelineStageInfo,
    StageBoundary,
    TensorSpec,
    distribute_layers_for_pipeline_stage,
)


@dataclasses.dataclass
class MyInput:              # PipelineInput
    input_ids: torch.Tensor


@dataclasses.dataclass
class MyTransfer:           # StageTransfer (the only role crossing P2P)
    hidden_states: torch.Tensor


@dataclasses.dataclass
class MyShared:             # SharedInput (passed to every stage)
    position_ids: torch.Tensor


@dataclasses.dataclass
class MyOutput:             # PipelineOutput
    logits: torch.Tensor


class MyModelChunk(
    nn.Module,
    ModuleSupportsPipelining[MyInput, MyTransfer, MyShared, MyOutput],
):
    def __init__(self, stage: PipelineStageInfo, config):
        super().__init__()
        self.stage = stage
        self.config = config

        # 1. Determine which layers live here.
        self.start_layer, self.end_layer = distribute_layers_for_pipeline_stage(
            config.n_layers, num_virtual_layers_pre=1, num_virtual_layers_post=1, stage=stage
        )

        # 2. Build sub-modules (ModuleDict keys keep the global layer index in parameter names).
        self.layers = nn.ModuleDict({
            str(layer): TransformerBlock(...)
            for layer in range(self.start_layer, self.end_layer)
        })

        # Only build embeddings on the first stage.
        if stage.is_current_stage_first:
            self.embed = nn.Embedding(...)

        # Only build the head on the last stage.
        if stage.is_current_stage_last:
            self.head = nn.Linear(...)

    def forward(self, inputs: MyInput | MyTransfer, shared: MyShared) -> MyTransfer | MyOutput:
        # Branch on the stage position, never on which argument is None.
        if self.stage.is_current_stage_first:
            x = self.embed(inputs.input_ids)
        else:
            x = inputs.hidden_states

        # Run local layers.
        for layer_idx in range(self.start_layer, self.end_layer):
            x = self.layers[str(layer_idx)](x)

        # The last stage produces the PipelineOutput; every other stage produces a StageTransfer.
        if self.stage.is_current_stage_last:
            return MyOutput(logits=self.head(x))
        return MyTransfer(hidden_states=x)

    # --- Protocol Implementation ---
    # Receives one microbatch of PipelineInput (not a global batch), so shapes are used as they are.
    # Returns a StageTransfer of TensorSpec descriptors and allocates no tensors.
    # The engine never calls this for the `incoming` edge of the first stage or the `outgoing` edge
    # of the last stage, so these edges need no special case.
    def stage_transfer_spec(self, pipeline_input: MyInput, boundary: StageBoundary) -> MyTransfer:
        batch_size, seq_len = pipeline_input.input_ids.shape
        return MyTransfer(
            hidden_states=TensorSpec(
                shape=(batch_size, seq_len, self.config.hidden_size), dtype=torch.bfloat16
            )
        )
```

## Supported Schedules

| Example JSON                                                          | Description                                                                                                                                                                                                       |
|:----------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `{"schedule": "inference"}`                                           | Inference only. Runs all forward passes and no backward passes.                                                                                                                                                   |
| `{"schedule": "gpipe"}`                                               | [GPipe](https://arxiv.org/abs/1811.06965). Hosts one stage per rank. Runs the forward pass of all microbatches before the backward pass.                                                                          |
| `{"schedule": "looped_bfs", "num_stages_per_rank": 2}`                | [Looped Breadth-First](https://arxiv.org/abs/2211.05953). Hosts several stages per rank. Runs all work for one stage before it moves to the next.                                                                 |
| `{"schedule": "1f1b", "num_stages_per_rank": 1, "zero_bubble": true}` | [Interleaved 1F1B](https://arxiv.org/abs/2104.04473), or [Interleaved Zero Bubble](https://arxiv.org/abs/2401.10241) with `zero_bubble`. Hosts several stages per rank. Zero Bubble splits the backward pass into input-gradient and weight-gradient parts. |
| `{"schedule": "zero_bubble_v"}`                                       | [Zero Bubble V](https://arxiv.org/abs/2401.10241). Hosts 2 stages per rank in a V shape. Splits the backward pass into input-gradient and weight-gradient parts.                                                  |
| `{"schedule": "dual_pipe_v"}`                                         | [DualPipeV](https://github.com/deepseek-ai/DualPipe). A bidirectional schedule that hosts 2 stages per rank in a V shape and pairs forward and backward passes of different microbatches.                         |

Without pipeline parallelism, d9d does not use the schedule.

Some schedules limit the number of microbatches per step:

*   `dual_pipe_v` needs at least `2 * pp_size` microbatches.
*   `1f1b` needs a microbatch count that is divisible by `max(1, num_microbatches // pp_size)`. A multiple of `pp_size` always works.

## Microbatches and Packs

Pipelining consumes a **pack**: a sequence of ready microbatches for one step. The pack length, and so the batch size, can change from step to step. Each stage infers buffer shapes per microbatch, so the microbatches in one pack can also differ in shape.

The schedule composes its program once per microbatch count and reuses it. It reallocates buffers when a microbatch shape differs from the previous step.

## Usage

### Within the Trainer

Pipelining is available in the [`Trainer`](../loop/train.md) framework. Set the schedule in the `pipelining` section of the `Trainer` config:

```yaml
pipelining:
  schedule:
    schedule: 1f1b
    num_stages_per_rank: 2
    zero_bubble: true
```

The `Trainer` builds the schedule and distributes the layers.

### Manual Usage

To use pipelining outside the `Trainer`, for example in a custom loop, call the `build_schedule` factory. A step runs on the bound parameters of a [parameter runtime](../parallel/runtime_internals.md) with the stages registered.

`build_schedule` takes a model provider instead of a built model. The model provider is a function that accepts a `PipelineStageInfo` and returns the `nn.Module` for that stage. This keeps construction consistent.

`build_schedule` also takes the program builder of the schedule. `build_program_builder` builds it from a schedule config. You can also pass your own builder (see [Building Custom Schedules](./internals.md#building-custom-schedules)).

```python
import torch.nn.functional as F
from torch import Tensor

from d9d.dist_context import BASE_DOMAIN, BaseDim, DistributedContext
from d9d.parallel.runtime import GradientBuckets, ParameterRuntime
from d9d.pipelining.api import PipelineStepHandler, parameter_group_roots
from d9d.pipelining.factory import PipelineSchedule1F1BConfig, build_program_builder, build_schedule


# 0. Define the step handler. It computes the loss per microbatch from the PipelineOutput of the
#    last stage. It can also override compute_context() to open a context around each forward and
#    backward pass of a stage.
class MyStepHandler(PipelineStepHandler[MyOutput]):
    def __init__(self, targets_microbatches: list[Tensor]):
        self._targets = targets_microbatches

    def process_outputs(self, outputs: MyOutput, microbatch_idx: int) -> Tensor:
        # Implement any custom logic here.
        current_target = self._targets[microbatch_idx]
        return F.cross_entropy(outputs.logits.view(-1, outputs.logits.shape[-1]), current_target.view(-1))


# 1. Define the configuration.
dist_context: DistributedContext = ...  # From init_dist_context()
pp_mesh = dist_context.mesh_for(BASE_DOMAIN)[BaseDim.PP]  # The pipeline-parallel mesh
model_config = ...
schedule_config = PipelineSchedule1F1BConfig(
    num_stages_per_rank=4,  # 4 virtual stages per rank
    zero_bubble=True  # Use the ZB1P variant
)

# 2. Build the per-microbatch inputs (the pack). The number of microbatches is decided here, per
#    step. Each stage receives one PipelineInput and one SharedInput per microbatch.
inputs_microbatches = tuple(MyInput(input_ids=mb) for mb in my_input_microbatches)
shared_microbatches = tuple(MyShared(position_ids=pos) for pos in my_position_microbatches)
targets_microbatches = [...]  # One target tensor per microbatch

# 3. Build the schedule and the model stages (the handler is passed per step, not here).
#    `modules` maps the global index of each stage on this rank to its module.
step_handler = MyStepHandler(targets_microbatches)
schedule_info, modules = build_schedule(
    pp_mesh=pp_mesh,
    program_builder=build_program_builder(schedule_config),
    model_provider=lambda stage: MyModelChunk(stage, model_config),  # Factory function
)

# 4. Register the stages with the parameter runtime. The marked modules are the roots of the parameter groups.
runtime = ParameterRuntime(gradients=GradientBuckets(local_size_mib=32))
for module in modules.values():
    runtime.register(module, parameter_group_roots(module))

# 5. Run the step and wait for the gradient reductions.
# The handler is passed to each step, so it can use per-step data (here, the targets).
with runtime.bind() as bound:
    schedule_info.schedule.step(
        inputs_microbatches=inputs_microbatches,
        shared_microbatches=shared_microbatches,
        handler=step_handler,
        parameters=bound,
    )
    bound.wait()
```

## API Reference

::: d9d.pipelining.api

::: d9d.pipelining.factory
