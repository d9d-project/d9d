# User Tasks

## About

A **task** defines the custom logic of a single train or inference step. A task implements the `Stateful` protocol, so it can store mutable state that is saved in checkpoints.

## TrainTask

A `TrainTask` builds the model inputs from each microbatch, computes the loss and updates the metrics.

**Init**: `create_metrics(...)`, `dump_hparams(...)`.

**Lifecycle**, for each microbatch of a step:

1.  `build_forward_inputs(...)` ->
2.  `compute_loss(...)` ->
3.  `update_metrics(...)`.

**Exit**: `finalize(...)`.

**State Management**: `state_dict(...)`, `load_state_dict(...)`.

**Events Registration**: `register_events(...)` links your methods to [event hooks](./events.md).

The model runs region by region with the [parameter runtime](../../parallel/runtime_internals.md), so a `TrainTask` must follow these rules:

*   **Loss**: `compute_loss(...)` must not read the parameters of the model, because it runs outside every region. It must not change the model outputs in place, because they are leaves of the autograd graph.
*   **Shared inputs**: The tensors of `shared` from `build_forward_inputs(...)` must not require gradients.

See the rules of [resumable forwards](../../pipelining/index.md#resumable-forwards) for the model side.

## InferenceTask

An `InferenceTask` defines the logic of a single inference step. It handles the forward-only flow and processes the outputs of the model (e.g. logits, hidden states).

**Lifecycle**, for each microbatch of a step:

1.  `build_forward_inputs(...)` ->
2.  `process_outputs(...)`.

**Exit**: `finalize(...)`.

**State Management**: `state_dict(...)`, `load_state_dict(...)`.

**Events Registration**: `register_events(...)` links your methods to the [event bus](./events.md).

## Random Numbers

The loop runs each hook with the global generators seeded from its own seed scope. Draw random decisions that must match across ranks in `build_forward_inputs()`, e.g. an MLM mask. All ranks that hold a part of the sample, including all pipeline stages, draw the same numbers there. See [Random Numbers in the Loop](../determinism.md).

## Task State

The raw `batch` is available only in `build_forward_inputs(...)`. The **state** carries side-data from `build_forward_inputs` to the later calls for the same microbatch. Use it for labels, masks, token counts or anything else the loss or the metrics need but the model does not return.

`TState`, the last type parameter of `TrainTask` / `InferenceTask`, declares the state. `TState` can be any PyTree:

*   a dataclass, for attribute access and strict typing;
*   a `TypedDict`, for dict access with checked keys;
*   a plain `dict`, for quick, untyped side-data;
*   **`None`**, for tasks that carry nothing.

`build_forward_inputs` returns the state. `compute_loss`, `process_outputs` and `update_metrics` read it back, fully typed.

```python
@dataclasses.dataclass
class MyState:
    target: torch.Tensor
    num_targets: torch.Tensor

# In build_forward_inputs:
target = ctx.batch.target
state = MyState(target=target, num_targets=(target != LM_IGNORE_INDEX).sum())
return BuildForwardInputsResult(input=..., shared=..., state=state)

# Later, in compute_loss (ctx.state is typed as MyState):
loss = loss_fn(ctx.pipeline_results, ctx.state.target)

# And in update_metrics:
ctx.metrics["num_targets"].update(ctx.state.num_targets)
```

Tensors stored in the state are detached from the autograd graph, so the cached state never keeps the graph alive.

## Task Input and Output Types

The task I/O uses the same PyTree roles as the model pipeline (see [Pipeline Parallelism](../../pipelining/index.md)). `TrainTask` is generic over `[TBatch, TPipelineInput, TSharedInput, TPipelineOutput, TState]`:

*   `TBatch`: the raw microbatch produced by the data stream.
*   `TPipelineInput`: the `PipelineInput` fed to the first stage.
*   `TSharedInput`: the `SharedInput` passed to every stage.
*   `TPipelineOutput`: the `PipelineOutput` produced by the last stage and read in `compute_loss`. For a single-head model, it is the output of that head. For a model with several named heads, it holds the output of each head, keyed by head name.

`build_forward_inputs` returns a `BuildForwardInputsResult` with the `input`, `shared` and `state` fields.

## Usage

```python
import dataclasses

import torch

from d9d.dist_context import DistributedContext
from d9d.loop.control import (
    BuildForwardInputsContext,
    BuildForwardInputsResult,
    ComputeLossContext,
    ComputeLossResult,
    TrainTask,
)
from d9d.models.io import SequenceHeadShared, SequenceInput, SequenceShared
from d9d.nn.head import LM_IGNORE_INDEX, SequenceCausalLMHeadShared, SequenceCausalLMOutput
from d9d_pytree import ScalarTree


@dataclasses.dataclass
class SFTBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor


@dataclasses.dataclass
class SFTState:
    labels: torch.Tensor


class SFTTask(
    TrainTask[
        SFTBatch,
        SequenceInput,
        SequenceHeadShared[SequenceCausalLMHeadShared],
        SequenceCausalLMOutput,
        SFTState,
    ]
):
    def __init__(self, dist_context: DistributedContext):
        self._dist_context = dist_context

    def build_forward_inputs(
        self, ctx: BuildForwardInputsContext[SFTBatch]
    ) -> BuildForwardInputsResult[SequenceInput, SequenceHeadShared[SequenceCausalLMHeadShared], SFTState]:
        # ctx.batch contains the output of the collator.
        # The SharedInput routes position IDs to the backbone and labels to the head.
        return BuildForwardInputsResult(
            input=SequenceInput(input_ids=ctx.batch.input_ids),
            shared=SequenceHeadShared(
                sequence=SequenceShared(position_ids=ctx.batch.position_ids),
                head=SequenceCausalLMHeadShared(labels=ctx.batch.labels),
            ),
            state=SFTState(labels=ctx.batch.labels),
        )

    def dump_hparams(self) -> ScalarTree:
        return super().dump_hparams()

    def compute_loss(self, ctx: ComputeLossContext[SequenceCausalLMOutput, SFTState]) -> ComputeLossResult:
        cross_entropy = ctx.pipeline_results.cross_entropy

        # Count the valid tokens (labels that are not padding). The loss of a variable-length batch needs it.
        num_loss_tokens = (ctx.state.labels != LM_IGNORE_INDEX).sum()

        # Average loss per valid token.
        total_loss = cross_entropy.sum() / num_loss_tokens

        return ComputeLossResult(
            loss=total_loss,
            # loss_weight weights this microbatch in the gradient average across microbatches and ranks.
            # Weighting by token count gives the true per-token average when token counts differ.
            loss_weight=num_loss_tokens / 1000,
        )
```

## API Reference

::: d9d.loop.control.task
