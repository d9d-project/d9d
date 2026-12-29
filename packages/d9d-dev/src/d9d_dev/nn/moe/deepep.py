from collections.abc import Sequence


def deepep_num_sms(sm_counts: Sequence[int], ranks_per_gpu: int, default: int) -> int:
    # DeepEP ranks wait for each other on the GPU and must use the same number of channels.
    min_sms = min(sm_counts)
    # Leave one SM per rank for other kernels. Each DeepEP channel needs a pair of SMs.
    num_sms = min(default, min_sms // ranks_per_gpu - 1)
    if num_sms < 2:
        raise ValueError(
            "DeepEP needs at least 2 SMs per rank plus one for other kernels. "
            f"The smallest GPU has {min_sms} SMs for {ranks_per_gpu} ranks. Use more GPUs."
        )
    return num_sms - num_sms % 2
