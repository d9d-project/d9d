import pytest
import torch
from d9d_autograd.split_backward import GLOBAL_GRAD_CONTEXT, GradDirection
from d9d_kernel.linear_cross_entropy import linear_cross_entropy
from torch.testing import assert_close

from d9d_kernel_dev.benchmark import relative_l2
from d9d_kernel_dev.linear_cross_entropy.reference_impl import linear_cross_entropy_torch

_IGNORE_INDEX = -100

# Largest relative L2 error of a gradient, about 3 times the error of the kernel against an fp64 reference.
_GRAD_TOLERANCE = {torch.float32: 2e-6, torch.float16: 1e-3, torch.bfloat16: 6e-3}


def _assert_grad_close(actual, expected, dtype, name):
    error = relative_l2(actual, expected)
    assert error <= _GRAD_TOLERANCE[dtype], f"{name}: relative error {error:.3g} > {_GRAD_TOLERANCE[dtype]}"


def _build_inputs(
    batch_shape: tuple[int, ...], hidden_size: int, vocab_size: int, dtype: torch.dtype, confident: bool = False
):
    weight = (torch.randn((vocab_size, hidden_size), device="cuda") / hidden_size**0.5).to(dtype)
    targets = torch.randint(0, vocab_size, batch_shape, device="cuda")
    hidden_states = torch.randn((*batch_shape, hidden_size), device="cuda") * 2
    if confident:
        # Hidden states close to the weight of the target give p_target of about 0.999. So the softmax gradient
        # of the target nearly cancels.
        hidden_states = weight[targets].float() * hidden_size**0.5 + hidden_states * 0.075
    hidden_states = hidden_states.to(dtype)
    # A frequent target collects the gradients of many tokens, and ignored tokens get no loss.
    flat_targets = targets.view(-1)
    flat_targets[: flat_targets.numel() // 3] = 7
    flat_targets[::5] = _IGNORE_INDEX
    grad_loss = torch.randn(batch_shape, device="cuda")
    return hidden_states, weight, targets, grad_loss


@pytest.mark.local
@pytest.mark.parametrize(
    ("batch_shape", "hidden_size", "vocab_size", "dtype", "grad_threshold", "max_buffer_bytes", "confident"),
    [
        # Vocabulary and hidden size that are not multiples of the tiles.
        ((300,), 96, 1000, torch.bfloat16, 0.0, 256 << 20, False),
        # One tile per vocabulary chunk.
        ((300,), 96, 1000, torch.bfloat16, 0.0, 1, False),
        ((300,), 96, 1000, torch.bfloat16, 2**-12, 1, False),
        ((2, 150), 512, 4099, torch.bfloat16, 2**-12, 256 << 20, False),
        ((129,), 64, 4099, torch.float16, 2**-12, 1 << 16, False),
        ((257,), 72, 515, torch.float32, 0.0, 256 << 20, False),
        ((257,), 72, 515, torch.float32, 2**-20, 1, False),
        ((512,), 256, 4000, torch.bfloat16, 0.0, 256 << 20, True),
        ((512,), 256, 4000, torch.bfloat16, 2**-12, 256 << 20, True),
    ],
)
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_linear_cross_entropy(
    batch_shape, hidden_size, vocab_size, dtype, grad_threshold, max_buffer_bytes, confident, temperature
):
    hidden_states, weight, targets, grad_loss = _build_inputs(batch_shape, hidden_size, vocab_size, dtype, confident)

    hidden_ref = hidden_states.double().requires_grad_()
    weight_ref = weight.double().requires_grad_()
    loss_ref = linear_cross_entropy_torch(
        hidden_ref, weight_ref, targets, ignore_index=_IGNORE_INDEX, temperature=temperature
    )
    loss_ref.backward(grad_loss.double())

    hidden = hidden_states.clone().requires_grad_()
    weight_k = weight.clone().requires_grad_()
    loss = linear_cross_entropy(
        hidden,
        weight_k,
        targets,
        ignore_index=_IGNORE_INDEX,
        temperature=temperature,
        grad_threshold=grad_threshold,
        max_buffer_bytes=max_buffer_bytes,
    )
    loss.backward(grad_loss)

    # The kernel accumulates the logits in fp32, so the loss has fp32 precision for any input dtype. The loss is a
    # difference of logits, so its error scales with them.
    logit_scale = (hidden_ref @ weight_ref.T / temperature).abs().max().item()
    assert loss.dtype == torch.float32
    assert_close(loss, loss_ref.float(), atol=1e-5 * logit_scale, rtol=1e-5)
    _assert_grad_close(hidden.grad, hidden_ref.grad, dtype, name="grad_hidden")
    _assert_grad_close(weight_k.grad, weight_ref.grad, dtype, name="grad_weight")
    assert torch.equal(hidden.grad[targets == _IGNORE_INDEX], torch.zeros_like(hidden.grad[targets == _IGNORE_INDEX]))


@pytest.mark.local
@pytest.mark.parametrize("grad_threshold", [0.0, 2**-12])
def test_linear_cross_entropy_empty(grad_threshold):
    hidden = torch.randn((0, 96), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn((1000, 96), device="cuda", dtype=torch.bfloat16, requires_grad=True)

    loss = linear_cross_entropy(
        hidden, weight, torch.zeros((0,), device="cuda", dtype=torch.long), grad_threshold=grad_threshold
    )
    loss.sum().backward()

    assert loss.shape == (0,)
    assert hidden.grad.shape == (0, 96)
    assert torch.equal(weight.grad, torch.zeros_like(weight))


@pytest.mark.local
@pytest.mark.parametrize("grad_threshold", [0.0, 2**-12])
def test_linear_cross_entropy_deterministic(grad_threshold):
    hidden_states, weight, targets, grad_loss = _build_inputs((2048,), 256, 8000, torch.bfloat16)

    results = []
    for _ in range(2):
        hidden = hidden_states.clone().requires_grad_()
        weight_k = weight.clone().requires_grad_()
        loss = linear_cross_entropy(hidden, weight_k, targets, grad_threshold=grad_threshold, max_buffer_bytes=1 << 20)
        loss.backward(grad_loss)
        results.append((loss, hidden.grad, weight_k.grad))

    for first, second in zip(*results, strict=True):
        assert torch.equal(first, second)


@pytest.mark.local
@pytest.mark.parametrize(
    ("grad_threshold", "max_buffer_bytes", "temperature"),
    [
        (2**-5, 256 << 20, 1.0),
        # Many vocabulary chunks, each with its own tiles to skip.
        (2**-2, 1 << 18, 0.7),
    ],
)
def test_linear_cross_entropy_skip_budget(grad_threshold, max_buffer_bytes, temperature):
    # With the identity as the weight, the gradient of the hidden states is the gradient of the logits divided by the
    # temperature. So the dropped gradient of each token is measurable. Peaked logits, as of a trained model, give
    # tiles to skip.
    n_tokens, vocab_size = 512, 4096
    targets = torch.randint(0, vocab_size, (n_tokens,), device="cuda")
    logits = torch.randn((n_tokens, vocab_size), device="cuda")
    logits[torch.arange(n_tokens, device="cuda"), targets] += 12
    # The other candidates of each token come from a few frequent entries.
    candidates = torch.randint(0, 64, (n_tokens, 8), device="cuda")
    logits.scatter_add_(1, candidates, torch.full(candidates.shape, 8.0, device="cuda"))
    # Gradients of different sizes, as RL advantages give them.
    grad_loss = torch.randn(n_tokens, device="cuda")

    def run(**kwargs):
        hidden = logits.clone().requires_grad_()
        weight = torch.eye(vocab_size, device="cuda", requires_grad=True)
        loss = linear_cross_entropy(hidden, weight, targets, temperature=temperature, **kwargs)
        loss.backward(grad_loss)
        return loss.detach(), hidden.grad, weight.grad

    loss, grad_hidden_exact, _ = run(grad_threshold=0.0)
    _, grad_hidden, grad_weight = run(grad_threshold=grad_threshold, max_buffer_bytes=max_buffer_bytes)

    dropped = temperature * (grad_hidden - grad_hidden_exact).abs().sum(dim=1)
    budget = grad_threshold * (grad_loss.abs() * -torch.expm1(-loss)).max()
    assert (dropped <= budget * (1 + 1e-4)).all()
    # The test checks the budget only if the pass skips logits.
    assert (grad_hidden == 0).float().mean() > 0.3
    # The logits of the targets are never skipped. A skipped one would be zero. The two passes compile their
    # kernels differently, so the log-sum-exp and the gradients of confident targets differ in the last bits.
    rows = torch.arange(n_tokens, device="cuda")
    assert_close(grad_hidden[rows, targets], grad_hidden_exact[rows, targets], rtol=1e-3, atol=1e-6)
    # With the identity as the weight, both gradients come from the same kept logit gradients.
    assert_close(grad_weight, grad_hidden.T @ logits, rtol=1e-4, atol=1e-6)


@pytest.mark.local
def test_linear_cross_entropy_targets_outside_vocabulary():
    hidden_states, weight, targets, grad_loss = _build_inputs((300,), 96, 1000, torch.bfloat16)
    # Past the vocabulary, in the padding of its last tile, and negative.
    targets[1:4] = torch.tensor([100000, 1010, -5])
    hidden = hidden_states.clone().requires_grad_()

    loss = linear_cross_entropy(hidden, weight, targets, grad_threshold=0.0, ignore_index=_IGNORE_INDEX)
    loss.backward(grad_loss)

    assert loss[1:4].isnan().all()
    assert loss[4:].isfinite().all()
    assert torch.equal(hidden.grad[1:4], torch.zeros_like(hidden.grad[1:4]))


@pytest.mark.local
def test_linear_cross_entropy_loss_in_place():
    # Exact gradients do not need the returned loss, so it can change in place, e.g. by a weight per token.
    hidden_states, weight, targets, grad_loss = _build_inputs((300,), 96, 1000, torch.bfloat16)
    hidden = hidden_states.clone().requires_grad_()

    loss = linear_cross_entropy(hidden, weight, targets, grad_threshold=0.0, ignore_index=_IGNORE_INDEX)
    loss.mul_(2)
    loss.backward(grad_loss)

    assert hidden.grad.isfinite().all()


@pytest.mark.local
@pytest.mark.parametrize(
    ("direction", "computes_hidden", "computes_weight"),
    [(GradDirection.inputs, True, False), (GradDirection.weight, False, True)],
)
def test_linear_cross_entropy_split_backward(direction, computes_hidden, computes_weight):
    hidden_states, weight, targets, grad_loss = _build_inputs((300,), 96, 1000, torch.bfloat16)

    hidden_full = hidden_states.clone().requires_grad_()
    weight_full = weight.clone().requires_grad_()
    linear_cross_entropy(hidden_full, weight_full, targets, grad_threshold=0.0).backward(grad_loss)

    hidden = hidden_states.clone().requires_grad_()
    weight_k = weight.clone().requires_grad_()
    loss = linear_cross_entropy(hidden, weight_k, targets, grad_threshold=0.0)
    with GLOBAL_GRAD_CONTEXT.with_directions(direction):
        loss.backward(grad_loss)

    assert (hidden.grad is not None) == computes_hidden
    assert (weight_k.grad is not None) == computes_weight
    if computes_hidden:
        assert torch.equal(hidden.grad, hidden_full.grad)
    if computes_weight:
        assert torch.equal(weight_k.grad, weight_full.grad)


@pytest.mark.local
@pytest.mark.parametrize(
    ("hidden_shape", "weight_shape", "targets_shape", "weight_dtype", "kwargs", "match"),
    [
        ((4, 16), (32, 8), (4,), torch.bfloat16, {}, r"Expected weight of shape \(vocab_size, 16\)"),
        ((4, 16), (32, 16), (5,), torch.bfloat16, {}, r"Expected targets of shape \(4,\)"),
        ((4, 16), (32, 16), (4,), torch.float32, {}, r"must have the same dtype"),
        ((4, 16), (32, 16), (4,), torch.bfloat16, {"temperature": 0.0}, r"temperature \(0.0\) must be positive"),
        (
            (4, 16),
            (32, 16),
            (4,),
            torch.bfloat16,
            {"grad_threshold": 1.0},
            r"grad_threshold \(1.0\) must be in \[0, 1\)",
        ),
    ],
)
def test_linear_cross_entropy_invalid_arguments(hidden_shape, weight_shape, targets_shape, weight_dtype, kwargs, match):
    hidden_states = torch.randn(hidden_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(weight_shape, device="cuda", dtype=weight_dtype)
    targets = torch.zeros(targets_shape, device="cuda", dtype=torch.long)

    with pytest.raises(ValueError, match=match):
        linear_cross_entropy(hidden_states, weight, targets, **{"grad_threshold": 0.0, **kwargs})
