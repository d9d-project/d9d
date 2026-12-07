"""Compile architecture-specific kernels without requiring each target GPU."""

import pytest
import triton
from d9d_kernel.dsa import attention as attention_kernels
from d9d_kernel.dsa import backward as backward_kernels
from d9d_kernel.dsa import forward as forward_kernels
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@pytest.mark.local
@pytest.mark.parametrize(
    ("capability", "grouped", "tma"),
    [
        (80, False, False),
        (89, False, False),
        (90, True, False),
        (100, True, True),
        (103, True, True),
        (103, False, False),
        (120, False, False),
    ],
)
@pytest.mark.parametrize("backward", [False, True])
def test_attention_codegen(capability, grouped, tma, backward):
    seq, heads, group, dim, value_dim = 129, 32, 8, 192, 128
    kv_heads = heads // group
    constants = {
        "S": seq,
        "H": heads,
        "GROUP": group,
        "COUNT": 35,
        "D": dim,
        "DV": value_dim,
        "QS": (seq * heads * dim, heads * dim, dim, 1),
        "KS": (seq * kv_heads * dim, kv_heads * dim, dim, 1),
        "VS": (seq * kv_heads * (dim + value_dim), kv_heads * (dim + value_dim), dim + value_dim, 1),
        "BS": (seq**2, 0, seq, 1),
        "SCALE": dim**-0.5,
        "BD": 256,
        "BV": 128,
        "HEADS": 16,
        "TMA": tma,
    }
    parameters = {
        "Q": "*bf16",
        "K": "tensordesc<bf16[1,256]>" if tma else "*bf16",
        "V": "tensordesc<bf16[1,128]>" if tma else "*bf16",
        "Idx": "*i32",
        "Bias": "*fp32",
        "Out": "*bf16",
        "Lse": "*fp32",
    }
    if backward:
        if grouped:
            constants.update(SPLITS=1, QUERY_START=0, QUERY_CHUNK=0, RUN_IF=None, HEAD_MAJOR_GRAD=False)
        constants["GS"] = (seq * heads * value_dim, heads * value_dim, value_dim, 1)
        parameters.update(Grad="*bf16", Dq="*bf16", Dk="*fp32", Dv="*fp32")
    if grouped:
        if not backward:
            constants.update(Scores=None, query_start=0)
        kernel = backward_kernels._backward_group if backward else forward_kernels._forward_group
    else:
        kernel = backward_kernels._backward_row if backward else forward_kernels._forward_row
        del constants["HEADS"], constants["TMA"]
    for config in attention_kernels._LAUNCH_CONFIGS[kernel]:
        constants.update(config.kwargs)
        signature = {name: "constexpr" if name in constants else parameters[name] for name in kernel.arg_names}
        compiled = triton.compile(
            ASTSource(kernel, signature, constants),
            target=GPUTarget("cuda", capability, 32),
            options={"num_warps": config.num_warps},
        )
        assert compiled.asm["cubin"]
        assert ("gather4" in compiled.asm["ptx"]) == tma
