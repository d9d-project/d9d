# Horizontal Parallelism

## About

The `d9d.parallel` package provides functions that distribute modules across device meshes. These strategies are "horizontal": they split work within one pipeline stage. Pipeline parallelism is "vertical": it splits the model into stages of layers.

## Design

### Placements, Not Wrappers

The strategies in this package only turn the parameters of a module into `DTensor`s with their placements. They add no hooks and no wrapper classes. The [parameter runtime](./runtime_internals.md) reads the placements and runs data parallelism around the regions of each module. It gathers sharded weights, puts local tensors into the modules and reduces the gradients. So one mechanism serves replicate parallelism, FSDP and HSDP.

d9d requires every trainable parameter in a distributed run to be a `DTensor`. This keeps the rest of the system simple:

*   **Checkpointing**: The checkpointing engine does not need to know the parallel strategy. It reads `DTensor.placements` to decide how to gather, deduplicate and save each tensor.
*   **Gradients**: The parameter runtime reads the placements to find the dimensions along which it gathers a parameter or sums its gradients.

Data parallelism shards parameters along the dimensions of `DATA_SHARD_DIMS`, e.g. `DenseDim.DP_CP_SHARD`. A `Shard` along another dimension belongs to the layer, e.g. the experts of expert parallelism, and the runtime leaves it alone.

### Composition over Monoliths

d9d does not use monolithic wrappers like `torch.nn.parallel.DistributedDataParallel` (DDP). You choose a strategy for each submodule:

*   Layer A can use FSDP.
*   Layer B, such as a router, can use replicate parallelism.
*   Layer C, such as an MoE layer, can use expert parallelism.

A tensor that several modules hold, e.g. a tied embedding and head, must be placed in one call on a module that contains all of them. Each call places every parameter once.

## Strategies

### Replicate Parallelism

`parallelize_replicate` replicates parameters across the mesh. Use it for data parallelism or context parallelism. The parameter runtime sums the gradients across the replicas in the final backward pass of a step, bucket by bucket.

### Expert Parallelism (MoE)

`parallelize_expert_parallel` applies expert parallelism to an `MoELayer`. It lives in `d9d.nn.moe` next to the layer, because it works only for that layer:

1.  It shards the experts (the `GroupedLinear` weights) along the `ep_shard` mesh dimension, so each GPU holds a subset of experts. Along `ep_replicate`, the experts are replicated.
2.  It replicates the router and the shared expert, if any, across the whole mesh.
3.  It switches the token dispatcher of the layer to [DeepEP](https://github.com/deepseek-ai/DeepEP). This requires the `d9d[backend-expert-parallel-deepep]` extra.

### Fully Sharded Data Parallel (FSDP)

`parallelize_fsdp` shards every parameter with `Shard(0)` along a one-dimensional mesh of a dimension in `DATA_SHARD_DIMS`. The parameter runtime gathers the weights of a group for its regions and reduce-scatters the gradients. For a multi-dimensional mesh, use `parallelize_hsdp`.

### Hybrid Sharded Data Parallel (HSDP)

`parallelize_hsdp` combines full sharding with replicate parallelism. It takes a multi-dimensional mesh and a `shard_dim` from `DATA_SHARD_DIMS`. It shards along `shard_dim`, replicates along all other dimensions and skips dimensions of size 1.

## Limits

The modules compute with local tensors only inside the regions of the parameter runtime. Outside them, a placed module holds `DTensor`s, so a forward pass with plain tensors fails. The training and inference loops run every pass inside regions. A custom loop must do the same, see [Parameter Runtime Internals](./runtime_internals.md#requirements). Among its requirements:

*   **Gradients**: Do not replace the gradients or set them to `None`, e.g. with `optimizer.zero_grad()`. The runtime zeroes them.
*   **Loss**: The loss runs outside every region, so it must not read parameters.
*   **Hooks**: Post-accumulate-grad hooks run once per step on the summed gradient. The forward hooks of resumable modules do not run.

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

parallelize_replicate(model, dense_mesh[DenseDim.DP_REPLICATE, DenseDim.CP_REPLICATE])
```

### Expert Parallelism

```python
from d9d.dist_context import EXPERT_DOMAIN, DistributedContext, ExpertDim
from d9d.nn.moe import MoELayer, parallelize_expert_parallel

ctx: DistributedContext = ...

# Dimensions: pp, ep_replicate, ep_shard, tp. Needs the expert section of the mesh configuration.
expert_mesh = ctx.mesh_for(EXPERT_DOMAIN)

model = MoELayer(...)

parallelize_expert_parallel(
    model,
    mesh_experts=expert_mesh[ExpertDim.EP_REPLICATE, ExpertDim.EP_SHARD],
    expert_shard_dim=ExpertDim.EP_SHARD,
)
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

## API Reference

::: d9d.parallel
