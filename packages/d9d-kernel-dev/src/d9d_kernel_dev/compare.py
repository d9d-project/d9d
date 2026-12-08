import torch

# A half-precision kernel rounds every element of its result, and the rounding errors of all summed products add up.
# Elementwise tolerances therefore fail on entries close to zero. The error of a whole row relative to the norm of
# the reference row stays near the unit roundoff of the dtype instead.
ROW_RTOL = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 5e-3, torch.bfloat16: 2e-2}
# A gradient subtracts two products of rounded values (dP - delta), which doubles the relative error of the output.
GRAD_RTOL = {torch.float64: 1e-10, torch.float32: 1e-5, torch.float16: 1e-2, torch.bfloat16: 4e-2}


def reference_leaves(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Returns detached copies in fp32, or float64 for float64 inputs, that collect the reference gradients."""
    return tuple(t.detach().to(torch.promote_types(t.dtype, torch.float32)).requires_grad_() for t in tensors)


def assert_rows_close(
    actual: torch.Tensor, expected: torch.Tensor, rtol: float, *, row_dims: int = 2, atol: float = 0.0
) -> None:
    """Checks the L2 error of each row relative to the norm of the reference row.

    A row is the slice over the last ``row_dims`` dimensions, e.g. all heads of one query. A row smaller than the RMS
    row norm of the reference is compared with the RMS norm instead. A row error up to ``atol`` always passes.

    Args:
        actual: Result to check.
        expected: Reference result of the same shape.
        rtol: Largest allowed row error relative to the row norm.
        row_dims: Number of trailing dimensions that form one row.
        atol: Row error that always passes.

    Raises:
        AssertionError: If the shapes differ, a result is not finite or a row error exceeds the tolerance.
    """
    if actual.shape != expected.shape:
        raise AssertionError(
            f"Expected actual of the reference shape ({tuple(expected.shape)}), got actual ({tuple(actual.shape)})."
        )
    got = actual.detach().double().flatten(-row_dims).flatten(0, -2)
    want = expected.detach().double().flatten(-row_dims).flatten(0, -2)
    if not torch.isfinite(want).all():
        raise AssertionError("The reference is not finite.")
    if not torch.isfinite(got).all():
        raise AssertionError(f"{int((~torch.isfinite(got)).any(-1).sum())} rows are not finite.")
    error = (got - want).norm(dim=-1)
    norm = want.norm(dim=-1)
    # A gradient row can cancel to almost zero, e.g. the query gradient of a query with one key is exactly zero. Its
    # rounding errors keep the scale of the summed terms: the backward computes delta = sum(dO * O) from the output
    # rounded to the dtype. A small row therefore gets the tolerance of a typical row.
    floor = norm.square().mean().sqrt()
    if floor == 0:
        if (error > atol).any():
            raise AssertionError(f"{int((error > atol).sum())} rows are nonzero, but the whole reference is zero.")
        return
    relative = (error - atol).clamp_min(0) / norm.clamp_min(floor)
    if relative.max() > rtol:
        worst = int(relative.argmax())
        raise AssertionError(
            f"Row {worst} has a relative error ({relative.max().item():.3g}) above rtol ({rtol:.3g}) at norm "
            f"({norm[worst].item():.3g}) and floor ({floor.item():.3g}). {int((relative > rtol).sum())} of "
            f"{relative.numel()} rows exceed it."
        )
