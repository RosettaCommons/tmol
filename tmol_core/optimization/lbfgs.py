"""Compact per-segment L-BFGS direction and two-loop recurrence shared across frontends."""

import sys


def _empty_direction(grad, Y, S, out_dtype, unbatched, execution):
    result = -grad
    if getattr(Y, "requires_grad", False) or getattr(S, "requires_grad", False):
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or torch_mod.is_grad_enabled():
            # Preserve autograd connectivity to empty/zero-width histories.
            result = result + execution.cast(Y.sum() * 0 + S.sum() * 0, out_dtype)
    return result.squeeze(0) if unbatched else result


def _project(execution, matrix, vector, single_segment, use_bmm):
    if single_segment:
        return execution.mv(matrix[0], vector[0])[None, :]
    if use_bmm:
        return execution.bmm(matrix, vector[..., None]).squeeze(-1)
    return execution.einsum("pik,pk->pi", matrix, vector)


def _expand(execution, coefficients, matrix, single_segment, use_bmm):
    if single_segment:
        return execution.mv(matrix[0].T, coefficients[0])[None, :]
    if use_bmm:
        return execution.bmm(coefficients[:, None, :], matrix).squeeze(1)
    return execution.einsum("pi,pik->pk", coefficients, matrix)


def compact_lbfgs_direction(
    grad,
    dirs,
    stps,
    history_start=0,
    *,
    execution,
    single_segment=False,
    use_bmm=False,
    rotate_history=False,
    promoted_history=None,
    pose_major=False,
    precomputed_sy=None,
):
    """Compact H0 = I L-BFGS solve with circular history slots rotated only in history space."""
    unbatched = grad.ndim == 1
    out_dtype = grad.dtype
    if unbatched:
        grad = grad[None, :]
    Y, S = (
        promoted_history
        if promoted_history is not None
        else (execution.float64(dirs), execution.float64(stps))
    )
    if unbatched:
        Y, S = Y[None, :, :], S[None, :, :]
    elif not pose_major:
        Y, S = Y.swapaxes(0, 1), S.swapaxes(0, 1)
    if Y.shape[1] == 0 or grad.shape[-1] == 0:
        return _empty_direction(grad, Y, S, out_dtype, unbatched, execution)
    q = -execution.float64(grad)
    a = _project(execution, S, q, single_segment, use_bmm)
    SY = precomputed_sy
    if SY is None:
        if single_segment:
            SY = execution.mm(S[0], Y[0].T)[None, ...]
        elif use_bmm:
            SY = execution.bmm(S, Y.swapaxes(-2, -1))
        else:
            SY = execution.einsum("pik,pjk->pij", S, Y)
    rotate = bool(rotate_history) or bool(history_start)
    if rotate:
        a = execution.roll(a, -history_start, dims=-1)
        SY = execution.roll(SY, (-history_start, -history_start), dims=(-2, -1))
    D = execution.diagonal(SY)
    R = execution.fill_diagonal_where(execution.triu(SY), D == 0, 1)
    u = execution.solve_triangular(R, a[..., None], upper=True).squeeze(-1)
    Du = D * u
    if rotate:
        u = execution.roll(u, history_start, dims=-1)
    q = q - _expand(execution, u, Y, single_segment, use_bmm)
    v = _project(execution, Y, q, single_segment, use_bmm)
    if rotate:
        v = execution.roll(v, -history_start, dims=-1)
    p = execution.solve_triangular(
        R.swapaxes(-2, -1), (Du - v)[..., None], upper=False
    ).squeeze(-1)
    if rotate:
        p = execution.roll(p, history_start, dims=-1)
    result = execution.cast(
        q + _expand(execution, p, S, single_segment, use_bmm), out_dtype
    )
    return result.squeeze(0) if unbatched else result


def two_loop_direction(
    gradient, steps, differences, inverse_curvatures, scale, count, execution
):
    """Apply chronological L-BFGS history with an explicit initial-Hessian scale."""
    coefficients = execution.zero_coefficients(inverse_curvatures)

    def backward(offset, state):
        q, coeffs = state
        i = count - 1 - offset
        alpha = execution.dot(steps[i], q) * inverse_curvatures[i]
        return (
            execution.add_scaled(q, differences[i], -alpha),
            execution.set_coefficient(coeffs, i, alpha),
        )

    q, coefficients = execution.fori_loop(0, count, backward, (-gradient, coefficients))

    def forward(i, direction):
        beta = execution.dot(differences[i], direction) * inverse_curvatures[i]
        return execution.add_scaled(direction, steps[i], coefficients[i] - beta)

    return execution.fori_loop(0, count, forward, q * scale)
