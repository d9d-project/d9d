# Parameter Runtime Internals

## About

The parameter runtime runs data parallelism with sharded parameters. The caller splits the forward pass of a module into regions, and each region uses the parameters of one parameter group. Before a region, the runtime gathers the weights of its group. After the backward pass of a group, it reduces the gradients of the group. This page is for readers who change the runtime or drive it from their own code.

## Parameter Groups and Regions

`register()` takes a module and the roots of its parameter groups, e.g. the decoder layers. A group holds the parameters of its root and its descendants, except those of other roots. The module itself is the root of a group with the remaining parameters, e.g. the embeddings and the head.

A region is a block of a pass between `enter()` of the pass and `exit()` of the returned `Region`. The caller decides where regions start and end. The first forward pass after `bind()` records the order of the groups, and every later pass must repeat it. The backward pass runs the regions in reverse order. `Region.unsharded_parameters` holds the unsharded parameters of the group. The input part of a split backward pass needs them.

A parameter that several groups hold is tied, e.g. a tied embedding and head. It must lie within one registered module.

## Sharded and Unsharded Parameters

Each parameter has two `nn.Parameter` objects:

*   **Sharded**: The parameter that the module, the optimizer and checkpoints see. It keeps its identity while the runtime is bound.
*   **Unsharded**: The local tensor that regions compute with. Autograd writes its gradient.

Inside a region, the modules of its group hold the unsharded parameters. On exit, the runtime puts the sharded ones back. A tied parameter has one unsharded parameter for all its owners, so autograd adds up its gradients.

The unsharded parameter has the dtype of the sharded one, and its gradient has `param.grad_dtype`.

## Buckets

The runtime puts the parameters into buckets, so that one collective serves many parameters:

*   **Gathered bucket**: Parameters with `Shard(0)` or `_StridedShard(0)` along one mesh dimension, which the module computes with as `Replicate()`. Each region all-gathers the bucket, and each backward pass reduce-scatters its gradients. A bucket holds the parameters of the same groups, so it usually covers one layer.
*   **Local bucket**: Trainable parameters without a gather. Regions compute with their local tensors. Autograd accumulates their gradients over the whole step, and the bucket fills up to `GradientBuckets.local_size_mib`.

The parameters of a bucket also share their process groups and dtypes. After the final backward pass of a step, a trainable bucket sums its gradients along each `Replicate` dimension with a `Partial()` compute gradient placement. A `Shard` that the module computes with, e.g. of the experts of expert parallelism, needs no collective. `distribute_parameters()` marks these region placements of each parameter on the modules that hold it.

## Buffer Layout

A trainable gathered bucket has three flat buffers:

*   **Weights**: The unsharded weights. The unsharded parameters view it.
*   **Gradients**: The unsharded gradients of one backward pass. The gradients of the unsharded parameters view it only during the regions of that pass, so a stray write cannot reach a buffer without memory.
*   **Gradient shard**: The reduced gradients of this rank for the whole step. The gradients of the sharded parameters view it.

The runtime frees the weights and the gradients with `untyped_storage().resize_(0)` and allocates them again with `resize_()`. The views stay valid, including those that autograd saved for the backward pass.

Each rank holds a padded chunk of the tensor that the regions compute with, as `torch.chunk` splits it, so the collectives need no uneven variants. Without kept shards, that tensor is the whole parameter. All-gather puts the chunks of one rank next to each other, but a parameter needs its own chunks together. One `split_with_sizes_copy()` per bucket reorders the gathered weights, and one `cat()` reorders the gradients for the reduce-scatter.

A local bucket has one flat gradient buffer for the whole step. The gradients of its sharded and unsharded parameters both view it.

## Forward Pass

Each region:

1.  Gathers the weights of its group, unless a previous region prefetched them.
2.  Starts the gather of the next group in the recorded order.
3.  Puts the unsharded parameters into the modules.
4.  On exit, puts the sharded parameters back and frees the weights that no other region and no prefetch holds.

The gathers of a region wait for an event that it records on the compute stream. So a gather never reads the shards before an earlier write, e.g. an optimizer step.

## Backward Pass

`ModuleBinding.start_backward(final)` and `ModuleBinding.start_backward_input()` start a pass over the regions in reverse order. `BackwardPass.enter()` opens the next one. Each region gathers its weights again and prefetches the group of the region before it. A gathered bucket allocates its gradients before the first region of the pass that writes them. After the last such region, it reduce-scatters them and adds the result to the gradient shard.

The method that starts the pass decides what it reduces:

*   **`start_backward(final=False)`**: The pass reduce-scatters the gathered buckets.
*   **`start_backward(final=True)`**: The last pass of the step also sums every bucket across replicas.
*   **`start_backward_input()`**: The pass writes no weight gradients and reduces nothing, e.g. the input pass of a split backward pass. A weight gradient that it writes raises after its region, unless another pass writes the same bucket at the time.

`wait()` ends the step. It waits for the reductions, frees the buffers of the step and runs the post-accumulate-grad hooks of the sharded parameters. `zero_grad()` starts the next step, and `bind()` starts the first one.

## Concurrent Passes

Several passes of one module can run at the same time. For example, two microbatches alternate their regions to hide the all-to-all of expert parallelism. Or the forward pass of a microbatch runs with the backward pass of the previous one. The regions of one pass run one after the other, but the regions of different passes can overlap in any way. The passes share the state of the module by counting its users:

*   **Weights**: A pass holds the weights of its open region and of its prefetched group. A gather starts only if the weights are not there yet, and they stay until the last holder releases them. So two microbatches whose regions alternate gather no more often than one microbatch.
*   **Unsharded parameters**: The modules hold the unsharded parameter while an open region of any pass uses it.
*   **Gradients**: The first backward pass that writes the gradients of a bucket prepares them, and the last one reduces them once. If a final pass is among them, the reduction also sums across replicas.

Each running pass holds the weights of up to two groups. So overlapping passes hold more gathered weights at a time than one pass.

## Streams

The compute stream is the current stream of `bind()` and of the steps. The collectives run on three side streams: the gathers, the reduce-scatters and the sums across replicas. The sums have their own stream, so they overlap with the reduce-scatters of the next buckets.

A buffer belongs to the stream that writes it. Only that stream reuses its memory, after the last read on another stream. So memory stays bounded however far the host runs ahead:

*   **Weights**: The gather stream reuses the weights of a group after the compute stream ends its last region. So each running pass keeps at most two groups gathered: the current one and the prefetched one.
*   **Gradients**: The compute stream reuses the gradients of a bucket after the reduce stream copies them. It waits for that copy only when the bucket two places later allocates its gradients, so the backward pass does not stall behind the reductions.

## Requirements

*   The runtime needs CUDA. `bind()` and the steps must run on one stream, because a buffer belongs to the stream that writes it.
*   A gathered parameter holds the `torch.chunk` chunk of the tensor that its regions compute with, as `distribute_parameters()` places it.
*   Every `DTensor` parameter has region placements from `distribute_parameters()`. They belong to the name of the parameter in its modules, so a module that replaces it after the placement keeps them.
*   Every microbatch and every rank must use the same group order. Every forward pass must enter the group of every parameter.
*   Every rank of a gather group must enter and exit the regions of its passes in the same order. A region gathers only the weights that no other pass holds, so another order would issue other collectives.
*   The regions of one pass run one after the other. A backward pass runs from its first region until its last one, until a region raises or until `zero_grad()`.
*   Every region must exit, also when its code raises, unless the bind closes. `Region.exit(error)` ends the pass of the region. A `with` block on a region exits it with the error of the block. `wait()` and `zero_grad()` raise while a region is open.
*   A pass writes a bucket from its first region of the bucket until it exits its last one, and the bucket reduces when no pass writes it. So the final backward pass must exit its last region of each bucket after every other pass that writes the bucket entered its first one.
*   A pass of `start_backward_input()` must not write weight gradients. While another pass writes the same bucket, the runtime cannot detect such a write, which adds to the gradients.
*   Every backward pass must run inside the regions of a `BackwardPass`. Outside them, the unsharded weights that autograd saved have no memory.
*   Gradients must accumulate in place: `backward(create_graph=True)` raises, and a hook must not set a gradient to `None`.
*   Tensor hooks of the sharded parameters do not run, because regions compute with the unsharded parameters. Post-accumulate-grad hooks run once per step in `wait()`.
*   The sharded weights can change between passes, e.g. by an optimizer step, a checkpoint load or an offload. The write must run on the compute stream and keep the parameter objects in their modules.

## Limits

*   Regions compute in the dtype of the sharded parameters. Mixed precision is deferred: it needs a compute dtype of its own for each parameter.
*   A gathered parameter that keeps a `Shard(0)` along a later mesh dimension stores a `_StridedShard(0)`. It describes the nested chunks only if dimension 0 divides by the product of the sizes of the kept dimensions, so `distribute_parameters()` requires that.
*   The all-gather and the reduce-scatter of a bucket share one process group, so NCCL runs them one after the other. In the backward pass, a prefetch waits for the reduce-scatter before it, which shows when the pass is bound by communication. This matters most when a forward and a backward pass overlap. A separate process group for the reduce-scatters is deferred: it must come from `DistributedContext`, which owns the process groups.
*   Several replica dimensions take one all-reduce each, which moves more data and waits longer than one all-reduce over all of them. One all-reduce is deferred: it needs a process group over the flattened dimensions, which must come from `DistributedContext`.

## Usage

The parameters must already be `DTensor`s with their placements, e.g. from `parallelize_hsdp()` or `distribute_parameters()`. Here, `model.region()` stands for the code of one region:

```python
runtime = ParameterRuntime(gradients=GradientBuckets(local_size_mib=32))
runtime.register(model, [model.layer])
roots = (model, model.layer, model)

with runtime.bind() as bound:
    binding = bound.module(model)

    forward, regions, hidden = binding.start_forward(), [], inputs
    for index, root in enumerate(roots):
        # A graph per region, so that the backward pass can run region by region.
        region_inputs = hidden.detach().requires_grad_(index > 0)
        with forward.enter(root):
            hidden = model.region(index, region_inputs)
        regions.append((region_inputs, hidden))
    forward.finish()

    backward, grad = binding.start_backward(final=True), None
    for region_inputs, outputs in reversed(regions):
        with backward.enter():
            torch.autograd.backward(outputs, grad)
        # The input gradient of a region seeds the backward pass of the region before it.
        grad = region_inputs.grad

    bound.wait()
    optimizer.step()
```

## API Reference

::: d9d.parallel.runtime
