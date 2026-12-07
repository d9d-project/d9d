import torch


def supports_sparse_triton(x: torch.Tensor) -> bool:
    """Returns whether the CUDA sparse tensor-core kernels support this device and input dtype."""
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype in {torch.float16, torch.bfloat16}
        and torch.cuda.get_device_capability(x.device)[0] >= 8
    )
