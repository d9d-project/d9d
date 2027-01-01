# Pipelining Internals

## About

This page explains the internals of the `d9d.pipelining` package. It is for developers who want to add new stage layouts or schedules, or change the execution engine.

!!! warning "Internal API"
    If you use the standard d9d training loop, you do not need to call this package. d9d sets up pipelining from its configuration. This page is for users who extend d9d.

## Architecture

### The Idea

d9d separates the **schedule structure** from the **runtime execution**.

1.  You write a builder (e.g. `1F1B`, `DualPipe`) that produces a list of logical actions per rank (e.g. `Forward(Stage=0, MB=1)`, `Backward(Stage=0, MB=0)`). You can let d9d add `Send`/`Recv` actions to your compute-only schedule. It derives them from data dependencies and orders them so the schedule does not deadlock.
2.  A simple virtual machine iterates over the action list and executes each action.

With this split, a research schedule such as Zero Bubble or DualPipeV is a list of actions. You do not write a state machine or recursive calls.

### Core Components

#### PipelineStage (`stage/stage.py`)

Wraps a user `nn.Module`. It does not decide *when* to run. It gives the actions and the executor the atomic operations of a pipeline stage, such as the forward and backward passes.

It consists of:

*   **Computation handlers**:
    *   `ForwardComputeHandler`: Runs the forward pass with `run_forward()` and caches the returned `StageForward`, the outputs and the `RegionGraph`, for the backward pass.
    *   `BackwardComputeHandler`: Runs the backward pass region by region on the `RegionGraph`. It can split the backward pass into `backward_input` (dI) and `backward_weight` (dW) for Zero Bubble schedules. The weight part of each region runs in the same region of the weight pass. The first stage sends no input gradients, so its weight action runs its whole backward pass.
*   **Regions**:
    *   `run_forward()`: Runs `forward_steps()` from boundary to boundary and opens a region of the parameter runtime for each group. Each differentiable tensor that crosses a boundary becomes a new leaf, so each region has its own autograd graph.
    *   `StageInputs`: The inputs of a stage, whose differentiable tensors also become leaves. On a stage without a previous stage, it passes the input gradients on to the inputs.
    *   `RegionGraph`: The cut graph of a forward pass. Its backward pass runs region by region. Code between regions reads no parameters, and its backward pass runs in a neighboring region.
*   **Communication handlers**: Own the P2P buffers for the forward and backward passes. Buffer sizes are inferred per microbatch, so the microbatches in a pack can differ in shape.

#### Actions (`runtime/action.py`)

The atomic instructions for the pipeline virtual machine.

*   `ForwardComputeAction`: Runs the forward pass for a microbatch.
*   `BackwardFullInputComputeAction`: Runs the backward pass. It computes gradients for the inputs only, or for the inputs and the weights.
*   `BackwardWeightComputeAction`: Computes the deferred weight gradients (used in Zero Bubble schedules).
*   `ForwardSendAction` / `ForwardReceiveAction` / `BackwardSendAction` / `BackwardReceiveAction`: Network I/O.
*   `ComposeAction`: Groups several actions into one. Schedules such as DualPipeV use it to pair a forward action and a backward action for overlap. The executor currently runs the grouped actions in order.

Actions are declarative and immutable.

#### Programs

A program is a `dict[int, list[ActionBase]]`: it maps each rank to its sequential list of actions.

The `d9d.pipelining.program.builder` package holds the `PipelineProgramBuilder` base class and the passes that help to build programs. The `d9d.pipelining.program.catalogue` package holds the ready programs: looped BFS (also used for GPipe and inference), interleaved 1F1B, Zero Bubble V and DualPipeV.

A program depends only on the microbatch count and the fixed pipeline topology. The `PipelineProgramCache` composes a program once per microbatch count and reuses it across steps. For each program, it keeps the action list of this rank and whether the program contains backward work. It also marks the last action of each stage that writes weight gradients as `final`. That action runs a [final backward pass](../parallel/runtime_internals.md#backward-pass), which also sums the gradients across replicas.

#### Executor (`runtime/executor.py`)

The `PipelineScheduleExecutor` is the runtime engine.

Each step, it receives a **pack** (a sequence of ready per-microbatch inputs) and a step handler. The handler opens a context around each forward and backward pass of a stage and processes the outputs of each microbatch. Then it:

1.  Gets the program for the pack length from the `PipelineProgramCache`.
2.  Configures the stage buffers for the pack. It sizes the P2P buffers of each microbatch separately, so microbatches can differ in shape. It skips this step when the shapes match the previous step.
3.  Iterates over the action list of this rank and applies each action.
4.  Waits for all pending sends to complete.
5.  Releases the forward cache and the receive buffers of every stage.

### Comparison with PyTorch

The d9d pipelining implementation borrows concepts from the `torch.distributed.pipelining` API, such as the Zero Bubble implementation. It restructures the code for clarity, type safety and modularity.

The main differences are a strict separation of concerns and composition over inheritance:

1.  **Decomposed stage logic**:
    *   **PyTorch**: A single `_PipelineStageBase` class manages P2P buffer allocation, gradient accumulation state, and forward/backward execution.
    *   **d9d**: The `PipelineStage` class is a thin orchestrator. It delegates the work to dedicated handlers.

2.  **Polymorphic actions vs. enumeration**:
    *   **PyTorch**: Represents schedule instructions with one generic `_Action` NamedTuple and an Enum (`_ComputationType.FORWARD`, `_ComputationType.SEND_F`, etc.).
    *   **d9d**: Uses a class hierarchy for actions (`ForwardComputeAction`, `ForwardSendAction`, `ComposeAction`). Each action implements `apply`, so the executor does not branch on an enum. Compiler passes such as `add_communication_ops` use `match`/`case` on the action classes. Each action carries its own fields (e.g., the `full_backward` flag), and the type checker covers them.

3.  **Builders vs. schedule classes**:
    *   **PyTorch**: Often couples the schedule definition with the runtime object. For example, the `Schedule1F1B` class both generates the order and executes it.
    *   **d9d**: Separates the **program builder**, which generates the actions, from the **executor**, which runs them. You can inspect a schedule before execution, or swap the scheduling algorithm without changing the executor.

## Building Custom Schedules

To build a new schedule, implement a `PipelineProgramBuilder`.

### Implement the Builder

```python
from d9d.pipelining.program.builder import (
    PipelineProgramBuilder,
    ScheduleStyle,
    add_communication_ops,
    build_stage_to_host_rank_topology,
)
from d9d.pipelining.runtime import (
    ActionBase,
    ForwardComputeAction,
)


class MyScheduleBuilder(PipelineProgramBuilder):
    def __init__(self, stages_per_rank: int):
        self._stages_per_rank = stages_per_rank

    @property
    def num_stages_per_rank(self) -> int:
        return self._stages_per_rank

    @property
    def topology_style(self) -> ScheduleStyle:
        return ScheduleStyle.loop

    @property
    def has_backward(self) -> bool:
        return True

    def compose(self, num_microbatches: int, pp_size: int) -> dict[int, list[ActionBase]]:
        num_stages = self._stages_per_rank * pp_size

        # Map logical stages to ranks.
        stage_to_rank = build_stage_to_host_rank_topology(
            pp_size=pp_size, num_stages=num_stages, style=ScheduleStyle.loop
        )

        actions: dict[int, list[ActionBase]] = {rank: [] for rank in range(pp_size)}

        # 1. Generate the compute schedule.
        for rank in range(pp_size):
            # ... custom logic that decides the order of forward and backward actions ...
            actions[rank].append(ForwardComputeAction(stage_idx=..., microbatch_idx=...))

        # 2. Add the communication actions derived from the data dependencies between stages.
        return add_communication_ops(
            compute_actions=actions, stage_to_rank=stage_to_rank, num_stages=num_stages
        )
```

### Run the Builder

Pass the builder to `build_schedule` instead of a built-in one:

```python
from d9d.pipelining.factory import build_schedule

schedule_info, modules = build_schedule(
    pp_mesh=pp_mesh,
    program_builder=MyScheduleBuilder(stages_per_rank=2),
    model_provider=model_provider,
)
```

The `Trainer` builds its schedule from the configuration, so it runs only the built-in schedules.

## API Reference

::: d9d.pipelining.stage

::: d9d.pipelining.runtime

::: d9d.pipelining.program.builder

::: d9d.pipelining.program.catalogue
