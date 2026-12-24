import torch


def tolerances(dtype: torch.dtype, *, bf16_atol: float = 3e-2) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 2e-2, 2e-2
    return 3e-2, bf16_atol
