import torch
import torch.nn.functional as F


def linear_cross_entropy_torch(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    temperature: float = 1.0,
) -> torch.Tensor:
    logits = hidden_states @ weight.T / temperature
    return F.cross_entropy(
        logits.flatten(0, -2).float(), targets.flatten(), ignore_index=ignore_index, reduction="none"
    ).view(targets.shape)
