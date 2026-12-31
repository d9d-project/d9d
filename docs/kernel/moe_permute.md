# MoE Permutation

## About

`d9d_kernel.moe_permute` moves the tokens of a Mixture-of-Experts layer to their experts and back. `moe_permute()` copies each token once for each of its experts and groups the copies by expert, as a grouped GEMM expects. `moe_unpermute()` sums the rows of each token in the original token order. The token dispatchers of [`MoELayer`](../nn/moe.md#token-dispatcher) call them.

## How It Works

*   **Order**: The rows are grouped by expert, and the rows of one expert keep the token order. An entry of `-1` in `topk_ids` gets no row, e.g. an expert that DeepEP marks as remote.
*   **Permute**: One kernel reads each token once and writes it to all of its rows. The routing weights move with the rows.
*   **Unpermute**: One kernel sums the rows of each token in fp32 and returns the sum in the dtype of the rows. It applies no routing weights, because the experts apply them. It needs no atomic adds, so the result is deterministic.
*   **Backward**: The two kernels are adjoint. The backward pass of the permute runs the unpermute kernel, and the backward pass of the unpermute runs the permute kernel.

The functions never synchronize with the host. The caller passes the number of rows, `num_out_rows`, from the host, and `moe_permute()` returns the rows of each expert on the device.

### Limits

*   The kernels need a GPU supported by Triton.
*   `num_out_rows` must equal the number of entries of `topk_ids` that are not `-1`. The functions do not check it, because the check would synchronize with the host.
*   The entries of `topk_ids` must be `-1` or local experts, from `0` to `num_experts - 1`.

## Usage

```python
import torch

from d9d_kernel.moe_permute import moe_permute, moe_unpermute

x = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
topk_weights, topk_ids = torch.rand(4096, 32, device="cuda").softmax(dim=-1).topk(8, dim=-1)

rows, row_weights, tokens_per_expert, row_map = moe_permute(
    x, topk_ids, topk_weights, num_experts=32, num_out_rows=topk_ids.numel()
)
# The experts process the rows of each expert and scale them by their routing weights.
expert_out = rows * row_weights[:, None].to(rows.dtype)
out = moe_unpermute(expert_out, row_map)
out.sum().backward()
```

## Benchmarks (bf16, RTX 3090)

`megatron-te` is the code that d9d vendored from [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) and [TransformerEngine](https://github.com/NVIDIA/TransformerEngine) before. Each token picks 8 distinct local experts. The throughput counts each token and each of its 8 rows once. The permute time includes the row map. The unpermute gets a row map built before the call.

=== "H = 2048, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

=== "H = 2048, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

=== "H = 4096, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

=== "H = 4096, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

=== "H = 7168, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

=== "H = 7168, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-geforce-rtx-3090.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

## Benchmarks (bf16, H100 80GB HBM3)

The same sweep on an NVIDIA H100 80GB HBM3, with torch 2.16.0 and triton 3.9.0. Its copy is about three times faster than the one of the RTX 3090, which leaves the row map of the permute visible: the forward pass reaches 1821 GB/s against 3019 GB/s in the backward pass, which gets its row map from the forward one.

=== "H = 2048, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 8}}
    ```

=== "H = 2048, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 2048, "num_experts": 32}}
    ```

=== "H = 4096, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 8}}
    ```

=== "H = 4096, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 4096, "num_experts": 32}}
    ```

=== "H = 7168, 8 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 8}}
    ```

=== "H = 7168, 32 experts"

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_permute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "forward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

    ```benchmark
    {"data": "moe_unpermute/nvidia-h100-80gb-hbm3.json", "mode": "backward", "config": {"hidden_size": 7168, "num_experts": 32}}
    ```

## API Reference

::: d9d_kernel.moe_permute
