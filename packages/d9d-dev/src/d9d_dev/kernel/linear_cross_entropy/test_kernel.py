import pytest
import torch
from d9d.autograd.split_backward import GLOBAL_GRAD_CONTEXT, GradDirection
from d9d.kernel.linear_cross_entropy import linear_cross_entropy
from torch.testing import assert_close

from d9d_dev.kernel.linear_cross_entropy.reference_impl import linear_cross_entropy_torch
from d9d_dev.nn.helper.compare import assert_angle_and_norm_close
from d9d_dev.nn.helper.tolerances import forward_tolerance_for, grad_tolerance_for

_IGNORE_INDEX = -100


def _build_inputs(
    batch_shape: tuple[int, ...], hidden_size: int, vocab_size: int, dtype: torch.dtype, confident: bool = False
):
    weight = (torch.randn((vocab_size, hidden_size), device="cuda") / hidden_size**0.5).to(dtype)
    targets = torch.randint(0, vocab_size, batch_shape, device="cuda")
    hidden_states = torch.randn((*batch_shape, hidden_size), device="cuda") * 2
    if confident:
        # Hidden states close to the weight of the target give p_target of about 0.999, so that the softmax
        # gradient of the target nearly cancels.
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
def test_linear_cross_entropy(batch_shape, hidden_size, vocab_size, dtype, grad_threshold, max_buffer_bytes, confident):
    hidden_states, weight, targets, grad_loss = _build_inputs(batch_shape, hidden_size, vocab_size, dtype, confident)

    hidden_ref = hidden_states.double().requires_grad_()
    weight_ref = weight.double().requires_grad_()
    loss_ref = linear_cross_entropy_torch(hidden_ref, weight_ref, targets, ignore_index=_IGNORE_INDEX)
    loss_ref.backward(grad_loss.double())

    hidden = hidden_states.clone().requires_grad_()
    weight_k = weight.clone().requires_grad_()
    loss = linear_cross_entropy(
        hidden,
        weight_k,
        targets,
        ignore_index=_IGNORE_INDEX,
        grad_threshold=grad_threshold,
        max_buffer_bytes=max_buffer_bytes,
    )
    loss.backward(grad_loss)

    # The kernel accumulates the logits in fp32, so the loss has fp32 precision for any input dtype. The loss is a
    # difference of logits, so its error scales with them.
    tolerance = forward_tolerance_for(torch.float32)
    logit_scale = (hidden_ref @ weight_ref.T).abs().max().item()
    assert loss.dtype == torch.float32
    assert_close(loss, loss_ref.float(), atol=tolerance.atol * logit_scale, rtol=tolerance.rtol)
    assert_angle_and_norm_close(hidden.grad, hidden_ref.grad, grad_tolerance_for(dtype), name="grad_hidden")
    assert_angle_and_norm_close(weight_k.grad, weight_ref.grad, grad_tolerance_for(dtype), name="grad_weight")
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
    ("direction", "computes_hidden", "computes_weight"),
    [(GradDirection.inputs, True, False), (GradDirection.weight, False, True)],
)
def test_linear_cross_entropy_split_backward(direction, computes_hidden, computes_weight):
    hidden_states, weight, targets, grad_loss = _build_inputs((300,), 96, 1000, torch.bfloat16)

    hidden_full = hidden_states.clone().requires_grad_()
    weight_full = weight.clone().requires_grad_()
    linear_cross_entropy(hidden_full, weight_full, targets).backward(grad_loss)

    hidden = hidden_states.clone().requires_grad_()
    weight_k = weight.clone().requires_grad_()
    loss = linear_cross_entropy(hidden, weight_k, targets)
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
    ("hidden_shape", "weight_shape", "targets_shape", "weight_dtype", "grad_threshold", "match"),
    [
        ((4, 16), (32, 8), (4,), torch.bfloat16, 0.0, r"Expected weight of shape \(vocab_size, 16\)"),
        ((4, 16), (32, 16), (5,), torch.bfloat16, 0.0, r"Expected targets of shape \(4,\)"),
        ((4, 16), (32, 16), (4,), torch.float32, 0.0, r"must have the same dtype"),
        ((4, 16), (32, 16), (4,), torch.bfloat16, 1.0, r"grad_threshold \(1.0\) must be in \[0, 1\)"),
    ],
)
def test_linear_cross_entropy_invalid_arguments(
    hidden_shape, weight_shape, targets_shape, weight_dtype, grad_threshold, match
):
    hidden_states = torch.randn(hidden_shape, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(weight_shape, device="cuda", dtype=weight_dtype)
    targets = torch.zeros(targets_shape, device="cuda", dtype=torch.long)

    with pytest.raises(ValueError, match=match):
        linear_cross_entropy(hidden_states, weight, targets, grad_threshold=grad_threshold)
