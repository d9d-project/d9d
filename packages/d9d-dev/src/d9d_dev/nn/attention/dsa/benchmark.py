"""Times BF16 attention with fixed indices and the full DSA layer including selection."""

import argparse
import csv
import sys
from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton.testing
from d9d.nn.attention import GroupedQuerySparseAttention, MultiHeadLatentSparseAttention
from d9d.nn.attention.dsa.selection import select_keys
from d9d.nn.attention.sdpa import TorchSdpaBackendConfig
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernels.dsa import IndexedKeys, indexed_attention
from torch.nn.attention import SDPBackend, sdpa_kernel


def _measure(forward: Callable[[], torch.Tensor], inputs: tuple[torch.Tensor, ...]) -> tuple[float, float]:
    out = forward()
    grad = torch.randn_like(out)
    fwd = triton.testing.do_bench(forward, return_mode="median")
    bwd = triton.testing.do_bench(
        lambda: torch.autograd.grad(out, inputs, grad, retain_graph=True), return_mode="median"
    )
    return fwd, bwd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--layer", choices=["gqa", "mla"], default="gqa")
    args = parser.parse_args()
    torch.manual_seed(7)
    seq, count = args.seq, min(args.top_k, args.seq)
    heads, kv_heads, dim, dv = (32, 8, 128, 128) if args.layer == "gqa" else (16, 16, 192, 128)
    hidden = heads * dv
    dtype = torch.bfloat16
    device = torch.device("cuda")
    x = torch.randn(1, seq, hidden, device=device, dtype=dtype, requires_grad=True)
    rope_dim = 64
    cos, sin = prepare_rotary_cos_sin_emb(10000, rope_dim, seq, device, dtype, RotaryEmbeddingStyle.HALF)
    rope = (cos.unsqueeze(0), sin.unsqueeze(0))
    writer = csv.writer(sys.stdout)
    writer.writerow(["gpu", "layer", "seq", "top_k", "path", "forward_ms", "backward_ms"])

    def report(name, forward, inputs):
        fwd, bwd = _measure(forward, inputs)
        writer.writerow([torch.cuda.get_device_name(), args.layer, seq, count, name, round(fwd, 3), round(bwd, 3)])
        sys.stdout.flush()

    def layer(backend):
        common = {
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "index_n_heads": 8,
            "index_head_dim": 64,
            "index_top_k": count,
            "rope_style": RotaryEmbeddingStyle.HALF,
            "sdpa_backend": backend,
        }
        if args.layer == "gqa":
            module = GroupedQuerySparseAttention(
                **common, num_key_value_heads=kv_heads, head_dim=dim, qk_norm_eps=None, rope_dim=rope_dim
            )
        else:
            module = MultiHeadLatentSparseAttention(
                **common,
                qk_nope_head_dim=dim - rope_dim,
                qk_rope_head_dim=rope_dim,
                v_head_dim=dv,
                kv_lora_rank=512,
                q_lora_rank=None,
                qk_down_norm_eps=1e-6,
            )
        module = module.to(device, dtype)
        module.reset_parameters()
        return module

    sparse = layer(None)
    dense = layer(TorchSdpaBackendConfig())
    dense.load_state_dict(sparse.state_dict())
    with torch.no_grad():
        q, k, v = sparse.attention.project_query_key_value(x, rope)
        index_q, index_k, weights = sparse.indexer.project(x, rope)
        ids = select_keys(index_q, index_k, weights, count, None)
        mask = IndexedKeys(ids, None).dense_mask(dtype)
    q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    report("indexed", lambda: indexed_attention(q, k, v, ids, None, dim**-0.5), (q, k, v))

    def masked_sdpa():
        padded = F.pad(v, (0, dim - dv)) if dim != dv else v
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), padded.transpose(1, 2), attn_mask=mask, enable_gqa=heads != kv_heads
        )[..., :dv].transpose(1, 2)

    report("masked_sdpa", masked_sdpa, (q, k, v))
    report("default_layer", lambda: sparse(x, None, rope), (x, *sparse.attention.parameters()))
    report("masked_layer", lambda: dense(x, None, rope), (x, *dense.attention.parameters()))
    if dim == dv:
        params = torch.backends.cuda.SDPAParams(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask, 0.0, False, heads != kv_heads
        )
        if torch.backends.cuda.can_use_cudnn_attention(params):
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                report("cudnn_sdpa", masked_sdpa, (q, k, v))
                report("cudnn_layer", lambda: dense(x, None, rope), (x, *dense.attention.parameters()))

    def training_loss():
        output, aux = sparse(x, None, rope, return_indexer_loss=True)
        return output.float().mean() + aux

    report("layer_with_sparse_kl", training_loss, (x, *sparse.parameters()))


if __name__ == "__main__":
    main()
