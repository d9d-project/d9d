import weakref

import pytest
import torch
from d9d.nn.attention import GroupedQuerySparseAttention, QwenSparseAttention, VarlenMetadata
from d9d.nn.positional import RotaryEmbeddingStyle
from d9d.nn.positional.rope import prepare_rotary_cos_sin_emb
from d9d_kernel.dsa import attention
from d9d_kernel.dsa.selected_kl import SelectedIndexerKL, selected_kl, stream_selected_kl
from d9d_kernel.qsa.kl import SelectedBlockKL
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="Hopper")
@pytest.mark.parametrize("layer_cls", [QwenSparseAttention, GroupedQuerySparseAttention])
@pytest.mark.parametrize("mode", ["checkpoint", "first", "last", "replace_teacher"])
def test_shared_teacher_and_gradients_on_a_packed_row(monkeypatch, layer_cls, mode):
    torch.manual_seed(55)
    device, dtype, n = torch.device("cuda"), torch.bfloat16, 2059
    common = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "rope_style": RotaryEmbeddingStyle.HALF,
        "rope_dim": 16,
        "index_head_dim": 32,
        "index_n_heads": 4,
        "qk_norm_eps": None,
    }
    if layer_cls is GroupedQuerySparseAttention:
        common["index_top_k"] = 2048
    model = layer_cls(**common).to(device, dtype)
    model.reset_parameters()
    x = torch.randn(1, n, 64, device=device, dtype=dtype, requires_grad=True)
    rope = tuple(z[None] for z in prepare_rotary_cos_sin_emb(10000, 16, n, device, dtype, RotaryEmbeddingStyle.HALF))
    packed = VarlenMetadata(torch.tensor([0, 3, 3, n], device=device, dtype=torch.int32), n - 3)
    monkeypatch.setattr(attention, "_SCORE_WORKSPACE_ELEMENTS", 4 * 2051 * 127)
    inner = model.attention.forward
    if mode == "checkpoint":
        monkeypatch.setattr(
            model.attention, "forward", lambda *args, **kw: checkpoint(inner, *args, use_reentrant=False, **kw)
        )
    else:

        def wrapped(x, *args, **kwargs):
            if mode == "replace_teacher":
                output, q, k = inner(x, *args, **kwargs)
                return output, q * 1.5, k
            first = inner(x * 1.5, *args, **kwargs)
            second = inner(x, *args, **kwargs)
            return first if mode == "first" else second

        monkeypatch.setattr(model.attention, "forward", wrapped)

    recorder = SelectedIndexerKL if layer_cls is GroupedQuerySparseAttention else SelectedBlockKL
    construct = recorder.__init__
    refs = []

    def track(instance, *args, **kwargs):
        construct(instance, *args, **kwargs)
        refs.append(weakref.ref(instance))

    monkeypatch.setattr(recorder, "__init__", track)
    finish = attention.TeacherScores.loss
    reused = []

    def finish_teacher(self, q, k):
        value = finish(self, q, k)
        reused.append(value is not None)
        return value

    monkeypatch.setattr(attention.TeacherScores, "loss", finish_teacher)
    regular = attention._indexed_forward
    consume = attention.TeacherScores.consume
    observed = []

    def consume_chunk(self, scores, start):
        observed.append(start)
        consume(self, scores, start)

    def evaluate():
        with set_checkpoint_early_stop(False):
            out, aux = model(x, rope, packed, return_indexer_loss=True)
        assert refs
        assert all(ref() is None for ref in refs)
        attention_params = tuple(model.attention.parameters())
        index_params = tuple(p for name, p in model.named_parameters() if not name.startswith("attention."))
        main_grads = torch.autograd.grad(out.square().mean(dtype=torch.float32), (x, *attention_params))
        aux_grads = torch.autograd.grad(1.25 * aux, index_params)
        return out.detach(), aux.detach(), *main_grads, *aux_grads

    monkeypatch.setattr(attention.TeacherScores, "consume", consume_chunk)
    actual = evaluate()
    assert reused == [mode == "checkpoint"]
    # A replay or a second call with this mask must bypass the shared score workspace.
    assert observed.count(0) == 1
    assert max(observed) > 0
    monkeypatch.setattr(attention, "_indexed_forward", lambda *args: regular(*args[:-1], None))
    expected = evaluate()
    torch.testing.assert_close(actual[1], expected[1], atol=2e-6, rtol=2e-5)
    for got, want in zip(actual, expected, strict=True):
        assert (got.float() - want.float()).norm() <= 0.008 * want.float().norm() + 1e-10


@pytest.mark.local
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8, reason="CUDA MMA")
def test_streamed_kl_shares_key_gradients_between_chunks():
    torch.manual_seed(42)
    n, d = 19, 32
    q = torch.randn(1, n, d, 4, device="cuda", dtype=torch.bfloat16).transpose(2, 3).requires_grad_()
    k = torch.randn(1, n, d, device=q.device, dtype=q.dtype).float().requires_grad_()
    gates = torch.randn(1, 4, n, device=q.device, dtype=torch.float32).transpose(1, 2).requires_grad_()
    tq = torch.randn(1, n, 8, d, device=q.device, dtype=q.dtype)
    tk = torch.randn(1, n, 2, d, device=q.device, dtype=q.dtype)
    ids = torch.arange(n, device=q.device, dtype=torch.int32).expand(1, n, n).clone()
    ids[:, ::6] = -1
    chunk = 5
    output = stream_selected_kl(q, k, gates, ids, tq, tk, 0.5, chunk)
    expected = (
        sum(
            selected_kl(
                q[:, i : i + chunk],
                k,
                gates[:, i : i + chunk],
                ids[:, i : i + chunk],
                tq[:, i : i + chunk],
                tk,
                None,
                0.5,
            )
            for i in range(0, n, chunk)
        )
        / n
    )
    output.add_(0.0)  # Like the separate KL, the scalar can be used as an in-place loss accumulator.
    torch.testing.assert_close(output, expected)
    inputs = q, k, gates
    for got, want in zip(
        torch.autograd.grad(output * -1.75, inputs), torch.autograd.grad(expected * -1.75, inputs), strict=True
    ):
        assert (got.float() - want.float()).norm() <= 0.007 * want.float().norm() + 1e-8


@pytest.mark.local
def test_inplace_teacher_update_invalidates_the_recording():
    state = attention.TeacherScores(lambda *_: None, lambda: torch.tensor(7.0), 1)
    query, key = torch.zeros(3), torch.ones(3)
    state.begin(query, key)
    query.add_(1)
    assert state.loss(query, key) is None
