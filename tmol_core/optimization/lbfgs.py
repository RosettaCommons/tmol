"""Compact per-segment L-BFGS direction with the mature H0 = I model.

Only array casting, native linear algebra and diagonal storage differ between
executors. Chronological/circular history ordering and the inverse-Hessian
formula live here once. Flags select the mature reduction layout explicitly.
"""

import sys


def _empty_direction(grad, Y, S, out_dtype, unbatched, execution):
    result = -grad
    if getattr(Y, "requires_grad", False) or getattr(S, "requires_grad", False):
        torch_mod = sys.modules.get("torch")
        if torch_mod is None or torch_mod.is_grad_enabled():
            # Preserve autograd connectivity to empty/zero-width histories.
            result = result + execution.cast(Y.sum() * 0 + S.sum() * 0, out_dtype)
    return result.squeeze(0) if unbatched else result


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
    """Compact solve with histories kept in their physical circular slots.

    Set ``rotate_history=True`` when the executor accepts a dynamic offset.
    This always rotates the small products, avoiding host truth conversion of
    ``history_start``. The default retains the mature zero-offset fast path.
    ``promoted_history`` optionally supplies caller-owned float64 (dirs, stps)
    buffers already refreshed for this call; ``pose_major=True`` indicates
    histories already have shape ``(poses, history, coordinates)``;
    ``precomputed_sy`` supplies the maintained float64 ``(poses, M, M)`` product
    ``S @ Y^T`` so the O(P M^2 N) GEMM is skipped entirely.
    """
    unbatched = grad.ndim == 1
    out_dtype = grad.dtype
    if unbatched:
        grad = grad[None, :]
    Y, S = (
        promoted_history
        if promoted_history is not None
        else (execution.float64(dirs), execution.float64(stps))
    )
    # Use pose-major views in all three products. Swapping the two leading
    # axes is a stride change; never rotate or copy the full histories.
    if unbatched:
        Y, S = Y[None, :, :], S[None, :, :]
    elif not pose_major:
        Y, S = Y.swapaxes(0, 1), S.swapaxes(0, 1)
    if Y.shape[1] == 0 or grad.shape[-1] == 0:
        return _empty_direction(grad, Y, S, out_dtype, unbatched, execution)
    q = -execution.float64(grad)

    def project(matrix, vector):
        if single_segment:
            return execution.mv(matrix[0], vector[0])[None, :]
        if use_bmm:
            return execution.bmm(matrix, vector[..., None]).squeeze(-1)
        return execution.einsum("pik,pk->pi", matrix, vector)

    def expand(coefficients, matrix):
        if single_segment:
            return execution.mv(matrix[0].T, coefficients[0])[None, :]
        if use_bmm:
            return execution.bmm(coefficients[:, None, :], matrix).squeeze(1)
        return execution.einsum("pi,pik->pk", coefficients, matrix)

    a = project(S, q)
    SY = precomputed_sy
    if SY is None:
        if single_segment:
            SY = execution.mm(S[0], Y[0].T)[None, ...]
        elif use_bmm:
            SY = execution.bmm(S, Y.swapaxes(-2, -1))
        else:
            SY = execution.einsum("pik,pjk->pij", S, Y)
    # Only the small history-space products need chronological ordering.
    # Coefficients return to physical slot order before multiplying S or Y.
    rotate = bool(rotate_history) or bool(history_start)
    if rotate:
        a = execution.roll(a, -history_start, dims=-1)
        SY = execution.roll(SY, (-history_start, -history_start), dims=(-2, -1))
    R = execution.triu(SY)  # upper-triangular incl. diagonal
    D = execution.diagonal(SY)  # D_i = s_i . y_i

    # Absent slots are all-zero; a unit diagonal keeps R invertible.
    R = execution.fill_diagonal_where(R, D == 0, 1)

    # u = R^-1 a; q = g - Y u; v = D u - Y^T q avoids forming Y^T Y.
    u = execution.solve_triangular(R, a[..., None], upper=True).squeeze(-1)
    Du = D * u
    if rotate:
        u = execution.roll(u, history_start, dims=-1)
    q = q - expand(u, Y)
    v = project(Y, q)
    if rotate:
        v = execution.roll(v, -history_start, dims=-1)
    v = Du - v
    # p = R^-T v
    p = execution.solve_triangular(
        R.swapaxes(-2, -1), v[..., None], upper=False
    ).squeeze(-1)
    if rotate:
        p = execution.roll(p, history_start, dims=-1)
    result = execution.cast(q + expand(p, S), out_dtype)
    return result.squeeze(0) if unbatched else result


def two_loop_direction(
    gradient, steps, differences, inverse_curvatures, scale, count, execution
):
    """Apply chronological L-BFGS history with an explicit initial-Hessian scale.

    Histories have shape (capacity, coordinates), or are host sequences of
    coordinate arrays. Only the first ``count`` entries are active. Execution
    owns compiled loops, dot/scaled-add operations and coefficient storage;
    the two-loop recurrence is shared unchanged across frameworks.
    """
    coefficients = execution.zero_coefficients(inverse_curvatures)

    def backward(offset, state):
        q, coefficients = state
        i = count - 1 - offset
        alpha = execution.dot(steps[i], q) * inverse_curvatures[i]
        q = execution.add_scaled(q, differences[i], -alpha)
        coefficients = execution.set_coefficient(coefficients, i, alpha)
        return q, coefficients

    q, coefficients = execution.fori_loop(0, count, backward, (-gradient, coefficients))

    def forward(i, direction):
        beta = execution.dot(differences[i], direction) * inverse_curvatures[i]
        return execution.add_scaled(direction, steps[i], coefficients[i] - beta)

    return execution.fori_loop(0, count, forward, q * scale)
