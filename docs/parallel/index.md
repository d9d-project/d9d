# Horizontal Parallelism

## About

The `d9d.parallel` package provides functions that distribute modules across device meshes. These strategies are "horizontal": they split work within one pipeline stage. Pipeline parallelism is "vertical": it splits the model into stages of layers.

## Design

### Placements

d9d requires every trainable parameter in a distributed run to be a `DTensor`. The strategies in this package set the placements of the parameters and add no hooks or wrapper classes. The other parts of d9d read the placements:

*   **Data parallelism**: The [parameter runtime](./runtime_internals.md) gathers the sharded weights for each region of a module and reduces the gradients. It serves replicate parallelism, FSDP and HSDP.
*   **Checkpointing**: The checkpointing engine reads `DTensor.placements` to gather, deduplicate and save each tensor.

Each strategy also sets the [region placements](#your-own-strategy) of the parameters: what the module computes with, and what its gradients are before the runtime reduces them. The strategies of data parallelism reduce the gradients along every dimension of their mesh. So pass them exactly the dimensions whose ranks take different data: not `PP` or `TP`, and no data-parallel dimension left out. The runtime does not sum along a left-out dimension, e.g. `DP_REPLICATE` under `parallelize_fsdp` over `DP_CP_SHARD` when `data_parallel` is larger than `dense.data_parallel_shard`. A `Shard` that the module computes with needs no collective, e.g. the experts along `ExpertDim.EP_SHARD`.

### Composition over Monoliths

d9d does not use monolithic wrappers like `torch.nn.parallel.DistributedDataParallel` (DDP). You choose a strategy for each submodule:

*   Layer A can use FSDP.
*   Layer B, such as a router, can use replicate parallelism.
*   Layer C, such as an MoE layer, can use expert parallelism.

Place a tied tensor, e.g. a shared embedding and head, in one call on a module that contains all its holders. Separate calls split the tie.

## Strategies

### Replicate Parallelism

`parallelize_replicate` replicates parameters across the mesh. Use it for data parallelism or context parallelism. The parameter runtime sums the gradients across the replicas.

### Expert Parallelism (MoE)

`parallelize_expert_parallel` applies expert parallelism to an `MoELayer`. It lives in `d9d.nn.moe` next to the layer, because it works only for that layer:

1.  It shards the experts (the `GroupedLinear` weights) along the `ExpertDim.EP_SHARD` mesh dimension, so each GPU holds a subset of experts. Along `ExpertDim.EP_REPLICATE`, the experts are replicated.
2.  It switches the token dispatcher of the layer to [DeepEP](https://github.com/deepseek-ai/DeepEP). This requires the `d9d[backend-expert-parallel-deepep]` extra.

The router and the shared expert, if any, are dense layers. Place them like the other dense layers, e.g. with `parallelize_hsdp` on the dense mesh.

### Fully Sharded Data Parallel (FSDP)

`parallelize_fsdp` shards every parameter with `Shard(0)` along a one-dimensional mesh. The parameter runtime gathers the weights for each region and reduce-scatters the gradients. For a multi-dimensional mesh, use `parallelize_hsdp`.

### Hybrid Sharded Data Parallel (HSDP)

`parallelize_hsdp` combines full sharding with replicate parallelism. It takes a multi-dimensional mesh and a `shard_dim`. It shards along `shard_dim`, replicates along all other dimensions and skips dimensions of size 1.

## Requirements

A placed module holds `DTensor`s. It gets local tensors only inside the regions of the parameter runtime, and a forward pass outside them fails. The training and inference loops run every pass in regions. A custom loop must follow the [requirements of the runtime](./runtime_internals.md#requirements), including these:

*   **Gradients**: Do not replace the gradients or set them to `None`, e.g. with `optimizer.zero_grad()`. Call `zero_grad()` of the bound parameters.
*   **Loss**: The loss must not read parameters. It runs outside every region.
*   **Hooks**: Post-accumulate-grad hooks run once per step on the summed gradient. The forward hooks of resumable modules do not run.

## Limits

The loops register only the model stages with the runtime. So a module outside the stages, e.g. a reference model that a task holds, cannot be placed yet.

## Usage

The examples below use the mesh domains of [Distributed Context](../dist_context/index.md). `MyCustomLayer` stands for your own module.

### Replicate Parallelism

```python
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DistributedContext
from d9d.parallel import parallelize_replicate

ctx: DistributedContext = ...

# Dimensions: pp, dp_replicate, dp_cp_shard, cp_replicate, tp.
dense_mesh = ctx.mesh_for(DENSE_DOMAIN)

model = MyCustomLayer(...)

parallelize_replicate(model, dense_mesh[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE])
```

### Expert Parallelism

```python
from d9d.dist_context import DENSE_DOMAIN, EXPERT_DOMAIN, DenseDim, DistributedContext, ExpertDim
from d9d.nn.moe import MoELayer, parallelize_expert_parallel
from d9d.parallel import parallelize_hsdp

ctx: DistributedContext = ...

# Dimensions: pp, ep_replicate, ep_shard, tp. Needs the expert section of the mesh configuration.
expert_mesh = ctx.mesh_for(EXPERT_DOMAIN)

model = MoELayer(...)

parallelize_expert_parallel(
    model,
    mesh_experts=expert_mesh[ExpertDim.EP_REPLICATE, ExpertDim.EP_SHARD],
    expert_shard_dim=ExpertDim.EP_SHARD,
)

# The router is a dense layer.
dense_mesh = ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE]
parallelize_hsdp(model.router, mesh=dense_mesh, shard_dim=DenseDim.DP_CP_SHARD)
```

### FSDP

```python
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DistributedContext
from d9d.parallel import parallelize_fsdp

ctx: DistributedContext = ...

dense_mesh = ctx.mesh_for(DENSE_DOMAIN)

model = MyCustomLayer(...)

parallelize_fsdp(model, mesh=dense_mesh[DenseDim.DP_CP_SHARD])
```

### HSDP

```python
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DistributedContext
from d9d.parallel import parallelize_hsdp

ctx: DistributedContext = ...

# Dimensions: pp, dp_replicate, dp_cp_shard, cp_replicate, tp.
dense_mesh = ctx.mesh_for(DENSE_DOMAIN)

model = MyCustomLayer(...)

parallelize_hsdp(
    model,
    mesh=dense_mesh[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE],
    shard_dim=DenseDim.DP_CP_SHARD,
)
```

### Your Own Strategy

`distribute_parameters()` places the parameters of a module with three lists of placements, one placement per mesh dimension:

*   **`placements`**: How the parameters are stored. After the step, their gradients have the placements of the parameters.
*   **`compute_placements`**: How the module sees the parameters inside a region.
*   **`compute_grad_placements`**: How the gradients of those tensors look before the runtime reduces them.

The compute placements and the compute gradient placements are the region placements of the parameter. Inside a region, the module computes with `param.redistribute(mesh, compute_placements).to_local(grad_placements=compute_grad_placements)`. The runtime supports these combinations along a dimension:

| `placements` | `compute_placements` | `compute_grad_placements` | Runtime |
|:-------------|:---------------------|:--------------------------|:--------|
| `Shard(0)` | `Replicate()` | `Partial()` | Gathers the shards for each region and reduce-scatters the gradients |
| `Replicate()` | `Replicate()` | `Partial()` | Sums the gradients |
| `Replicate()` | `Replicate()` | `Replicate()` | Nothing: the replicas compute the same gradients |
| `Shard(k)` | `Shard(k)` | `Shard(k)` | Nothing: the module computes with its shard |

The runtime gathers along one dimension at most.

A norm under sequence parallelism is placed for HSDP and replicated along `TP`. Each tensor-parallel rank computes the part of its own tokens, so the gradients are partial sums along `TP` too:

```python
from d9d.dist_context import DENSE_DOMAIN, DenseDim, DistributedContext
from d9d.parallel import distribute_parameters
from torch.distributed.tensor import Partial, Replicate, Shard

ctx: DistributedContext = ...

norm = MyCustomNorm(...)

distribute_parameters(
    norm,
    ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE, DenseDim.TP],
    [Replicate(), Shard(0), Replicate(), Replicate()],
    compute_placements=[Replicate(), Replicate(), Replicate(), Replicate()],
    compute_grad_placements=[Partial(), Partial(), Partial(), Partial()],
)
```

Without sequence parallelism, the tensor-parallel ranks compute the same gradients, so `compute_grad_placements` ends with `Replicate()` instead.

On the gathered dimension, `Shard(0)` means a chunk of the tensor that the module computes with. So a parameter can keep other shards next to it. For example, HSDP over a layer whose weight tensor parallelism splits by rows:

```python
layer = MyTensorParallelLayer(...)

distribute_parameters(
    layer,
    ctx.mesh_for(DENSE_DOMAIN)[DenseDim.DP_REPLICATE, DenseDim.DP_CP_SHARD, DenseDim.CP_REPLICATE, DenseDim.TP],
    [Replicate(), Shard(0), Replicate(), Shard(0)],
    compute_placements=[Replicate(), Replicate(), Replicate(), Shard(0)],
    compute_grad_placements=[Partial(), Partial(), Partial(), Shard(0)],
)
```

DTensor nests the shards in mesh order, so here the parameter stores `_StridedShard(0)` along `DP_CP_SHARD`. A kept `Shard(0)` after the gathered dimension requires that dimension 0 divides by the product of the sizes of the kept dimensions.

## API Reference

::: d9d.parallel
