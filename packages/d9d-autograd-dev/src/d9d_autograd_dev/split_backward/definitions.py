import dataclasses
from typing import TypeVar

import torch
from d9d_autograd.split_backward import GradDirection, needs_input_grad
from torch import nn


@dataclasses.dataclass
class Transfer:
    x: torch.Tensor


@dataclasses.dataclass
class Shared:
    y: torch.Tensor


class CustomMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return torch.matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors

        grad_a = grad_b = None

        if needs_input_grad(ctx, 0, GradDirection.inputs):
            grad_a = torch.matmul(grad_output, b.transpose(-1, -2))
        if needs_input_grad(ctx, 1, GradDirection.weight):
            grad_b = torch.matmul(a.transpose(-1, -2), grad_output)

        return grad_a, grad_b


class SplitBackwardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(8, 8) / 4)
        self.w2 = nn.Parameter(torch.randn(8, 8) / 4)
        self.w3 = nn.Parameter(torch.randn(8, 8) / 4)
        self.act = nn.GELU()

    def forward(self, inputs: Transfer, shared: Shared) -> Transfer:
        r = CustomMatmul.apply(inputs.x, self.w1)
        r = r * 1.05
        r = r @ self.w2
        r = self.act(r) + shared.y
        r = CustomMatmul.apply(r, self.w3)
        return Transfer(x=r)


def register_grad_hooks(model: SplitBackwardModel) -> dict[str, int]:
    counts = {"w1": 0, "w2": 0, "w3": 0}

    def _make_hook(name: str):
        def _update_counts(param):
            counts[name] += 1

        return _update_counts

    if model.w1.requires_grad:
        model.w1.register_post_accumulate_grad_hook(_make_hook("w1"))
    if model.w2.requires_grad:
        model.w2.register_post_accumulate_grad_hook(_make_hook("w2"))
    if model.w3.requires_grad:
        model.w3.register_post_accumulate_grad_hook(_make_hook("w3"))
    return counts


def check_grad_hooks_ran(state: dict[str, int], count: int, override_w1: int | None = None):
    if override_w1 is not None:
        assert state["w1"] == override_w1
    else:
        assert state["w1"] == count
    assert state["w2"] == count
    assert state["w3"] == count


def extract_grad(x: torch.Tensor) -> torch.Tensor | None:
    if x.grad is None:
        return None

    return x.grad.detach().clone()


def _snapshot_grad(model: SplitBackwardModel, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "x": extract_grad(x),
        "y": extract_grad(y),
        "w1": extract_grad(model.w1),
        "w2": extract_grad(model.w2),
        "w3": extract_grad(model.w3),
    }


def do_standard_backward(model: SplitBackwardModel, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    out = model(Transfer(x=x), Shared(y=y)).x
    loss = out.mean()
    loss.backward()
    snapshot = _snapshot_grad(model, x, y)
    model.zero_grad()
    x.grad = None
    y.grad = None
    return snapshot


TModel = TypeVar("TModel", bound=SplitBackwardModel)


def build_model(model_cls: type[TModel]) -> TModel:
    torch.manual_seed(42)
    return model_cls().cuda()


def build_inputs(x_with_grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(4242)
    x = torch.randn(128, 8, requires_grad=x_with_grad, device="cuda")
    y = torch.randn(128, 8, requires_grad=False, device="cuda")
    return x, y
