import torch


def merge_attention_torch(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    out_b: torch.Tensor | None,
    lse_b: torch.Tensor | None,
    sink: torch.Tensor | None,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    lses = [lse_a] if lse_b is None else [lse_a, lse_b]
    outs = [out_a] if out_b is None else [out_a, out_b]
    if sink is not None:
        lses.append(sink.float().expand_as(lse_a))
    lse = torch.logsumexp(torch.stack(lses), dim=0)
    safe_lse = lse.masked_fill(lse == float("-inf"), 0.0)
    out = sum(o.float() * torch.exp(lse_i - safe_lse).T.unsqueeze(-1) for o, lse_i in zip(outs, lses, strict=False))
    return out.to(dtype), lse


def attention_sink_gradient_torch(
    out: torch.Tensor, lse: torch.Tensor, grad_out: torch.Tensor, grad_lse: torch.Tensor | None, sink: torch.Tensor
) -> torch.Tensor:
    empty = lse == float("-inf")
    sink_probs = torch.exp(sink.float() - lse.masked_fill(empty, 0.0)).masked_fill(empty, 0.0)
    grad = -(grad_out.float() * out.float()).sum(dim=-1).T
    if grad_lse is not None:
        grad = grad + grad_lse
    return (sink_probs * grad).sum_to_size(sink.shape).to(sink.dtype)
