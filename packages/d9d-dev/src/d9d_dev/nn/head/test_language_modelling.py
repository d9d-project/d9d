import pytest
import torch
from d9d.nn.head import LM_IGNORE_INDEX, SequenceCausalLMHeadShared, SplitLanguageModellingHead
from d9d_kernel.linear_cross_entropy import linear_cross_entropy


@pytest.mark.local
@pytest.mark.parametrize(("temperature", "grad_threshold"), [(1.0, 0.0), (0.7, 2**-5)])
def test_split_language_modelling_head(temperature, grad_threshold):
    head = SplitLanguageModellingHead(
        split_vocab_size={"regular": 1000, "special": 24},
        split_order=["regular", "special"],
        hidden_size=96,
        grad_threshold=grad_threshold,
    ).cuda()
    hidden_states = torch.randn((2, 150, 96), device="cuda")
    labels = torch.randint(0, 1024, (2, 150), device="cuda")
    labels[:, ::7] = LM_IGNORE_INDEX
    grad_loss = torch.randn((2, 150), device="cuda")

    hidden = hidden_states.clone().requires_grad_()
    loss = head(hidden, SequenceCausalLMHeadShared(labels=labels, temperature=temperature)).cross_entropy
    loss.backward(grad_loss)

    # The head concatenates the weights of its splits in split_order.
    weight = torch.cat([head.lm_head["regular"].weight, head.lm_head["special"].weight]).detach()
    hidden_ref = hidden_states.clone().requires_grad_()
    loss_ref = linear_cross_entropy(
        hidden_ref,
        weight,
        labels,
        ignore_index=LM_IGNORE_INDEX,
        temperature=temperature,
        grad_threshold=grad_threshold,
    )
    loss_ref.backward(grad_loss)

    assert torch.equal(loss, loss_ref)
    assert torch.equal(hidden.grad, hidden_ref.grad)
