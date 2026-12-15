# Parameter Runtime Internals

## About

The `ParameterRuntime` is the engine of data parallelism that its caller drives region by region. A region is a part of the forward pass that needs the parameters of one parameter group. Modules keep their sharded parameters. Around each region, the runtime puts the unsharded parameters of its group into the modules. After the backward pass of a group, it reduces the gradients that are complete. This page is for readers who change the runtime or write code that drives it.

## Lifecycle

The `ParameterRuntime` holds the configuration and the registered modules. The `BoundParameters` that `bind()` returns holds what exists only while the modules are bound. A job uses them in this order:

1.  `ParameterRuntime.register()` adds a module and the roots of its parameter groups, once per module.
2.  `ParameterRuntime.bind()` plans the buckets, creates the unsharded parameters and the gradient buffers, and returns the `BoundParameters`.
3.  Each step starts with `BoundParameters.zero_grad()`, runs the forward and backward passes of every microbatch, and ends with `BoundParameters.wait()`.
4.  `BoundParameters.close()` releases the buffers and sets the `.grad` of the sharded parameters to `None`. A second call does nothing. After it, `bind()` binds the modules again, e.g. after an offload.

As a context manager, `BoundParameters` calls `close()` on exit. Its other methods raise `ValueError` after `close()`. While a `BoundParameters` is open, `register()` and a second `bind()` raise. Two binds would point the gradients of the sharded parameters at their own buffers. If `bind()` fails, it releases what it built, and the runtime can bind again.

A `ModuleParameters` object holds no memory after `close()`. Its `forward()` and `backward()` then raise, so take it again with `parameters()` from each new `BoundParameters`.

## Parameter Groups

A parameter group is the set of parameters that a region needs. Its root is a module that `register()` receives. The group holds the parameters of the root and its descendants, except those of other roots. The registered module is the root of its own group, which holds the parameters outside every other group. A module without other roots is one group.

`register()` raises if a root is repeated, is the module itself or lies outside it.

A parameter that several groups hold is a tied parameter, e.g. a tied embedding and LM head.

## Sharded and Unsharded Parameters

Each parameter has two `nn.Parameter` objects:

*   **Sharded**: The parameter that the module, the optimizer and checkpoints see. It is a `DTensor`, or a plain tensor in a job without parallelism. It never changes identity.
*   **Unsharded**: The local tensor that regions compute with. Autograd writes its gradient.

Around each region, the runtime writes the unsharded parameters into `module._parameters` and restores the sharded ones on exit. A tied parameter has one unsharded parameter for all its owners, so autograd adds up their gradients.

The unsharded parameter of a gathered parameter views the weight buffer of its bucket. The unsharded parameter of a parameter without a gather views its local tensor, so optimizer writes reach it directly.

The unsharded parameters keep the dtype of the sharded ones. The gradients use `param.grad_dtype`. A trainable parameter with `grad_dtype = None` raises in `bind()`, because a gradient buffer needs one dtype. Without training, the unsharded parameters require no gradients.

## Buckets

The runtime puts parameters into buckets, so that one collective serves many parameters. Many small collectives cost more launches and reach less bandwidth than one large one.

*   **Gathered bucket**: Parameters that data parallelism shards with `Shard(0)` along a dimension of `gather_dims`. Each region gathers their weights with one all-gather. If the bucket is trainable, each backward pass reduces its gradients with one reduce-scatter.
*   **Local bucket**: Trainable parameters without a gather. Regions compute with their local tensors, and autograd accumulates into the gradient buffer of the bucket directly.

Parameters share a gathered bucket when they share the groups that hold them, so a gathered bucket holds e.g. one decoder layer. They must also share the process groups and the dtypes. Local buckets fill up to `bucket_size_mib`.

After the final backward pass of a step, every trainable bucket sums its gradients over the `Replicate` dimensions of the mesh. The runtime leaves a `Shard` along any other dimension to the layer, e.g. the experts of expert parallelism.

## Buffers

The weights of a gathered bucket live in one weight buffer, and its unsharded parameters are views of it. The runtime frees its memory with `untyped_storage().resize_(0)` and takes it back with `resize_()`. The tensor objects stay, so the views that autograd saved in the forward pass stay valid. Replacing `.data` would break them.

`torch.chunk` makes the first chunk the largest, so the shard of each rank is padded to its size and the collectives need no uneven variants. All-gather places the chunks of one rank next to each other, but a parameter needs its own chunks next to each other. One `split_with_sizes_copy()` per bucket converts between the layouts. The reduce-scatter converts back with one `cat()`.

A trainable gathered bucket has a gradient buffer and a gradient shard:

*   **Gradient buffer**: The full gradient in the layout of the weights. Autograd writes it. It lives from the first region of a backward pass that writes it until the end of that pass.
*   **Gradient shard**: The shard of this rank after the reduce-scatter. It lives while the runtime is bound, and the `.grad` of the sharded parameter views it.

A local bucket has one gradient buffer of full size. The `.grad` of the sharded and of the unsharded parameter both view it.

`scale_grads()` and `zero_grad()` change the gradient shards and the gradient buffers of local buckets in place. So if a post-accumulate-grad hook replaces a gradient, `wait()` copies the new value back. `wait()` raises if a gradient was replaced between `zero_grad()` and `wait()`.

## Streams

The compute stream is the current stream of `bind()` and of the steps. A buffer belongs to the stream that writes it, and only that stream frees its memory. Before it frees a buffer, it waits for an event after the last read on another stream. So the memory stays bounded however far the host runs ahead:

*   **Weights**: The gather stream writes them and the compute stream reads them. Before the weights of a region are freed, the gather stream waits for the end of that region. So the gather of a group starts only after the compute of the group two regions before it. At most about two groups are gathered.
*   **Gradient buffer**: The compute stream writes it, and the reduce stream copies it into the layout of the reduce-scatter. A wait for that copy right away would stall the backward pass behind the reductions. So the compute stream frees a gradient buffer when the bucket two places later allocates its own, and frees the rest at the end of the pass.

The sums across replicas run on a third stream, so they overlap with the reduce-scatters of the next buckets.

## The Step

### Forward

`ModuleParameters.forward()` runs a forward pass, and each region runs inside `ForwardPass.region()` with the root of its group, or `None` for a region without a group. For each region, it:

1.  Records an event on the compute stream. Every gather of the region waits for it, so it never reads stale shards.
2.  Gathers the weights of the group, unless a previous region prefetched or kept them.
3.  Starts the gather of the group of the next region in the recorded order.
4.  Puts the unsharded parameters into the modules for the region.
5.  Puts the sharded parameters back and frees the weights that the next group does not use.

The first forward pass after `bind()` records the order of its groups on exit. It raises if the order omits a parameter. Later passes must follow the recorded order, and each region raises if it does not.

### Backward

`ModuleParameters.backward()` starts a backward pass over the recorded order. Each region runs inside `BackwardPass.region()`, which takes the regions in reverse order. The region gathers the weights as in the forward pass and prefetches the group of the region before it. Then it reduces the buckets whose gradients are complete:

*   **Gathered bucket**: The gradient buffer is allocated at the last region of the bucket in forward order, the first one of the backward pass. After the backward of the region that comes first in forward order, the bucket reduce-scatters and adds the result to the gradient shard. It does so on every backward pass.
*   **Local bucket**: Autograd accumulates over all backward passes of the step, and the bucket reduces only after the final one.

The kind of a pass decides what it reduces:

*   **`BackwardKind.intermediate`**: The pass reduce-scatters the gathered buckets.
*   **`BackwardKind.final`**: The last pass of the step also sums the gradients across replicas. A pass after it raises, because it would add gradients to the summed ones.
*   **`BackwardKind.inputs`**: The pass reduces nothing, e.g. the input pass of a split backward pass. It must write no weight gradients, e.g. with `inputs=` of `torch.autograd.backward()`.

The runtime reduces only gradients that autograd accumulates in place. `backward(create_graph=True)` replaces the gradient instead, so the reduction raises.

If a region raises, its pass leaves partial gradients. The pass then refuses further regions, and the next pass that writes gradients raises until `zero_grad()` clears them.

### Finish

`wait()` raises if a trainable bucket has no reduction in a final pass, or if a gradient was replaced. Then it orders the compute stream after the reductions and frees the gradient buffers and the unsharded weights. Last, it runs the post-accumulate-grad hooks of the sharded parameters. `wait()` runs once per step: a second call raises, also after a hook raised, so no hook runs twice.

A parameter that gets no gradient in the backward passes keeps a zero gradient. [Gradient Synchronization](./grad_sync.md) raises in this case instead.

`zero_grad()` starts the next step. It clears the gradients and drops the unsharded weights. `invalidate_weights()` drops the unsharded weights before a checkpoint load.

`close()` also empties the unsharded parameters. So a graph that the caller still holds, e.g. through a logged loss, keeps no gradient buffer and no local data.

## Limits

*   The runtime needs CUDA. `bind()` and the steps must run on one stream.
*   A gathered parameter is sharded with `Shard(0)` along one dimension of `gather_dims`, with the chunk sizes of `torch.chunk`, and along no other dimension.
*   A parameter can be tied only within one registered module.
*   Every microbatch and every rank must use the same group order. Every forward pass must enter the group of every parameter.
*   Gradients must accumulate in place: `backward(create_graph=True)` raises, and a hook must not set a gradient to `None`.
*   Tensor hooks of the sharded parameters do not run, because regions compute with the unsharded parameters. Use post-accumulate-grad hooks, as with FSDP2.
*   Weights that a region keeps or prefetches stay until `wait()`, `zero_grad()` or `invalidate_weights()`. A write to the sharded weights at another time, e.g. an optimizer step after an evaluation that left a prefetch, needs `invalidate_weights()` first.
*   Regions compute in the dtype of the sharded parameters. The runtime has no mixed precision.
*   The all-gather and the reduce-scatter of a bucket use one process group, so NCCL runs them one after the other. In the backward pass, the gather of the next group waits for the reduce-scatter of the previous one. This is a stopgap: a separate process group for the reductions must come from `DistributedContext`, which owns the process groups.
*   The sum across several replica dimensions runs one all-reduce per dimension, as [Gradient Synchronization](./grad_sync.md) does. This is a stopgap: one all-reduce needs a process group over the flattened dimensions, which `DistributedContext` does not provide yet.

## Usage

The parameters must already be `DTensor`s with their placements, e.g. from `distribute_tensor()`, and not wrapped by FSDP. The caller runs the regions of a module in the same order on every microbatch. Here, `model.region()` stands for the code of one region:

```python
runtime = ParameterRuntime(gather_dims={DenseDim.DP_CP_SHARD}, bucket_size_mib=32, training=True)
runtime.register(model, [model.layer])
roots = (model, model.layer, model)

with runtime.bind() as bound:
    parameters = bound.parameters(model)
    bound.zero_grad()

    regions, hidden = [], inputs
    with parameters.forward() as forward:
        for index, root in enumerate(roots):
            # A graph per region, so that the backward pass can run region by region.
            region_inputs = hidden.detach().requires_grad_(index > 0)
            with forward.region(root):
                hidden = model.region(index, region_inputs)
            regions.append((region_inputs, hidden))

    backward, grad = parameters.backward(BackwardKind.final), None
    for region_inputs, outputs in reversed(regions):
        with backward.region():
            torch.autograd.backward(outputs, grad)
        # The input gradient of a region seeds the backward pass of the region before it.
        grad = region_inputs.grad

    bound.wait()
    optimizer.step()
```

## API Reference

::: d9d.parallel.runtime
