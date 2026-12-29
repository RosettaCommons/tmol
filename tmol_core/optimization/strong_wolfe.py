"""Host L-BFGS/strong-Wolfe policy shared by ligand refinement executors.

Adapted from PyTorch torch/optim/lbfgs.py (BSD-3-Clause); copyright notices and
license are retained in PYTORCH_LICENSE.
"""

from math import isfinite

from .lbfgs import two_loop_direction


def _is_empty(array):
    size = getattr(array, "size", None)
    if isinstance(size, int):
        return size == 0
    numel = getattr(array, "numel", None)
    return numel() == 0 if callable(numel) else len(array) == 0


def _is_finite_grad(execution, g):
    return _is_empty(g) or isfinite(float(execution.abs_max(g)))


def _is_finite_scalars(f_val, gtd_val):
    return isfinite(f_val) and isfinite(float(gtd_val))


def _bracket_order(bracket):
    if not bracket[1][4]:
        return 0, 1
    if not bracket[0][4]:
        return 1, 0
    return (0, 1) if bracket[0][1] <= bracket[1][1] else (1, 0)


def _cubic_interpolate(execution, x1, f1, g1, x2, f2, g2, bounds=None):
    # ported from https://github.com/torch/optim/blob/master/polyinterp.lua
    if x1 > x2:
        x1, f1, g1, x2, f2, g2 = x2, f2, g2, x1, f1, g1
    xmin_bound, xmax_bound = bounds if bounds is not None else (x1, x2)
    midpoint = (xmin_bound + xmax_bound) / 2.0
    if x1 == x2:
        return midpoint

    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1**2 - g1 * g2
    if d2_square >= 0:
        d2 = execution.sqrt(d2_square)
        denom = g2 - g1 + 2 * d2
        if denom == 0:
            return midpoint
        min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / denom)
        if min_pos != min_pos:
            return midpoint
        return min(max(min_pos, xmin_bound), xmax_bound)
    return midpoint


def _guard_zoom_step(t, t0, t1, insuf_progress):
    b_lo, b_hi = (t0, t1) if t0 <= t1 else (t1, t0)
    eps = 0.1 * (b_hi - b_lo)
    if min(b_hi - t, t - b_lo) < eps:
        if insuf_progress or t >= b_hi or t <= b_lo:
            t = b_hi - eps if abs(t - b_hi) < abs(t - b_lo) else b_lo + eps
            return t, False
        return t, True
    return t, False


def strong_wolfe(
    execution,
    obj_func,
    x,
    t,
    d,
    f,
    g,
    gtd,
    c1=1e-4,
    c2=0.9,
    tolerance_change=1e-9,
    max_ls=25,
):
    """Return value, gradient, step and evaluation count from bracket/zoom."""
    # ported from https://github.com/torch/optim/blob/master/lswolfe.lua
    if max_ls != max_ls:
        raise ValueError("max_ls must not be NaN")
    g = execution.clone(g)
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = execution.dot(g_new, d)
    v0 = _is_finite_scalars(f, gtd)
    t_prev, f_prev, g_prev, gtd_prev, v_prev = 0, f, g, gtd, v0
    ls_iter = 0
    while ls_iter < max_ls:
        trial_ok = _is_finite_scalars(f_new, gtd_new)
        armijo_fail = (
            not trial_ok
            or not (f_new <= f + c1 * t * gtd)
            or (ls_iter > 1 and not (f_new < f_prev))
        )
        if not armijo_fail and abs(gtd_new) <= -c2 * gtd:
            return f_new, g_new, t, ls_func_evals
        if armijo_fail or gtd_new >= 0:
            bracket = [
                (t_prev, f_prev, g_prev, gtd_prev, v_prev),
                (t, f_new, execution.clone(g_new), gtd_new, trial_ok),
            ]
            break

        tmp = t
        t = _cubic_interpolate(
            execution,
            t_prev,
            f_prev,
            gtd_prev,
            t,
            f_new,
            gtd_new,
            bounds=(t + 0.01 * (t - t_prev), t * 10),
        )
        t_prev, f_prev, g_prev, gtd_prev, v_prev = (
            tmp,
            f_new,
            execution.clone(g_new),
            gtd_new,
            trial_ok,
        )
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = execution.dot(g_new, d)
        ls_iter += 1
    else:
        bracket = [
            (0, f, g, gtd, v0 and _is_finite_grad(execution, g)),
            (
                t,
                f_new,
                g_new,
                gtd_new,
                _is_finite_scalars(f_new, gtd_new)
                and _is_finite_grad(execution, g_new),
            ),
        ]
        b = bracket[_bracket_order(bracket)[0]]
        return b[1], b[2], b[0], ls_func_evals

    insuf_progress = False
    low_pos, high_pos = _bracket_order(bracket)
    d_norm = execution.abs_max(d)
    while ls_iter < max_ls:
        t0, t1 = bracket[0][0], bracket[1][0]
        if abs(t1 - t0) * d_norm < tolerance_change:
            break
        t = _cubic_interpolate(
            execution,
            t0,
            bracket[0][1],
            bracket[0][3],
            t1,
            bracket[1][1],
            bracket[1][3],
        )
        t, insuf_progress = _guard_zoom_step(t, t0, t1, insuf_progress)
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = execution.dot(g_new, d)
        ls_iter += 1

        trial_ok = _is_finite_scalars(f_new, gtd_new)
        if (
            not trial_ok
            or not (f_new <= f + c1 * t * gtd)
            or not (f_new < bracket[low_pos][1])
        ):
            bracket[high_pos] = (t, f_new, execution.clone(g_new), gtd_new, trial_ok)
            low_pos, high_pos = _bracket_order(bracket)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                return f_new, execution.clone(g_new), t, ls_func_evals
            if gtd_new * (bracket[high_pos][0] - bracket[low_pos][0]) >= 0:
                bracket[high_pos] = bracket[low_pos]
            bracket[low_pos] = (t, f_new, execution.clone(g_new), gtd_new, trial_ok)

    b = bracket[low_pos]
    return b[1], b[2], b[0], ls_func_evals


def _record_curvature(execution, old_dirs, old_steps, rho, history_size, y, s, scale):
    ys = execution.dot(y, s)
    if ys > 1e-10 and isfinite(ys):
        yy = execution.dot(y, y)
        if yy > 0 and isfinite(yy) and isfinite(new_scale := ys / yy):
            if len(old_dirs) == history_size:
                old_dirs.pop(0)
                old_steps.pop(0)
                rho.pop(0)
            old_dirs.append(y)
            old_steps.append(s)
            rho.append(1.0 / ys)
            return new_scale
    return scale


def _set_coeff(coefficients, index, value):
    coefficients[index] = value
    return coefficients


def _fori_loop(start, stop, body, state):
    for index in range(start, stop):
        state = body(index, state)
    return state


class _HostTwoLoop:
    __slots__ = ("dot", "add_scaled")

    def __init__(self, execution):
        self.dot = execution.dot
        self.add_scaled = execution.add_scaled

    @staticmethod
    def zero_coefficients(inverse_curvatures):
        return [None] * len(inverse_curvatures)

    set_coefficient = staticmethod(_set_coeff)
    fori_loop = staticmethod(_fori_loop)


def _make_two_loop(execution):
    if (two_loop := getattr(execution, "two_loop", None)) is not None:
        return two_loop
    host = _HostTwoLoop(execution)
    return lambda grad, steps, dirs, rho, scale: two_loop_direction(
        grad, steps, dirs, rho, scale, len(dirs), host
    )


def _validate_optimizer_settings(
    max_iter, history_size, lr, c1, c2, line_search_max_iter, relative_loss_tolerance
):
    if max_iter < 0 or history_size < 1 or lr < 0:
        raise ValueError("invalid L-BFGS iteration, history or learning-rate setting")
    if not 0 < c1 < c2 < 1:
        raise ValueError("expected 0 < c1 < c2 < 1")
    if line_search_max_iter is not None and line_search_max_iter < 1:
        raise ValueError("line_search_max_iter must be positive")
    if relative_loss_tolerance is not None and relative_loss_tolerance < 0:
        raise ValueError("relative_loss_tolerance must be nonnegative")


def _stop_reason(
    execution,
    loss,
    previous_loss,
    gradient,
    grad_max,
    direction,
    step,
    n_iter,
    n_eval,
    limits,
):
    max_iter, max_eval, tol_grad, tol_change, rel_tol = limits
    if n_iter == max_iter:
        return "max_iter", None
    if n_eval >= max_eval:
        return "max_eval", None
    if (execution.abs_max(gradient) if grad_max is None else grad_max) <= tol_grad:
        return "gradient_tolerance", None
    sv = None
    if tol_change is not None:
        sv = direction * step
        if execution.abs_max(sv) <= tol_change:
            return "step_tolerance", sv
        if abs(loss - previous_loss) < tol_change:
            return "loss_tolerance", sv
    if rel_tol is not None and 2 * abs(loss - previous_loss) <= rel_tol * (
        abs(loss) + abs(previous_loss) + 1e-10
    ):
        return "relative_loss_tolerance", sv
    return None, sv


def lbfgs_minimize(
    value_and_grad,
    x,
    execution,
    *,
    max_iter,
    history_size=50,
    lr=1,
    max_eval=None,
    tolerance_grad=1e-7,
    tolerance_change=1e-9,
    c1=1e-4,
    c2=0.9,
    line_search_max_iter=None,
    relative_loss_tolerance=None,
    accepted_step=None,
):
    """Minimize one flat real coordinate array with mature strong-Wolfe policy."""
    _validate_optimizer_settings(
        max_iter,
        history_size,
        lr,
        c1,
        c2,
        line_search_max_iter,
        relative_loss_tolerance,
    )
    if max_eval is None:
        max_eval = max_iter * 5 // 4
    x = execution.clone(x)
    loss, gradient = value_and_grad(x)
    loss = float(loss)
    n_eval, n_iter, reason = 1, 0, "max_iter"
    old_dirs, old_steps, rho = [], [], []
    previous_gradient = direction = step = step_vec = None
    scale = 1
    compute_direction = _make_two_loop(execution)

    def evaluate(base, alpha, search_dir):
        value, grad = value_and_grad(execution.add_scaled(base, search_dir, alpha))
        return float(value), grad

    limits = (
        max_iter,
        max_eval,
        tolerance_grad,
        tolerance_change,
        relative_loss_tolerance,
    )

    if _is_empty(x) or execution.abs_max(gradient) <= tolerance_grad:
        reason = "gradient_tolerance"
    else:
        while n_iter < max_iter:
            n_iter += 1
            if n_iter == 1:
                direction = -gradient
                g_sum = execution.abs_sum(gradient)
                step = (min(1.0, 1.0 / g_sum) if g_sum > 0 else 1.0) * lr
            else:
                scale = _record_curvature(
                    execution,
                    old_dirs,
                    old_steps,
                    rho,
                    history_size,
                    gradient - previous_gradient,
                    direction * step if step_vec is None else step_vec,
                    scale,
                )
                direction = compute_direction(gradient, old_steps, old_dirs, rho, scale)
                step = lr
            previous_gradient, previous_loss = execution.clone(gradient), loss
            gtd = execution.dot(gradient, direction)
            if tolerance_change is not None and gtd > -tolerance_change:
                reason = "directional_derivative"
                break

            rem = max_eval - n_eval
            loss, gradient, step, evaluations = strong_wolfe(
                execution,
                evaluate,
                x,
                step,
                direction,
                loss,
                gradient,
                gtd,
                c1=c1,
                c2=c2,
                max_ls=(
                    rem
                    if line_search_max_iter is None
                    else min(rem, line_search_max_iter - 1)
                ),
            )
            x = execution.add_scaled(x, direction, step)
            n_eval += evaluations
            step_vec = grad_max = None
            if relative_loss_tolerance is not None and step == 0:
                grad_max = execution.abs_max(gradient)
                if grad_max > tolerance_grad:
                    reason = "line_search_failed"
                    break
            if accepted_step is not None:
                accepted_step(n_iter, x, loss, gradient)
            stop, step_vec = _stop_reason(
                execution,
                loss,
                previous_loss,
                gradient,
                grad_max,
                direction,
                step,
                n_iter,
                n_eval,
                limits,
            )
            if stop is not None:
                reason = stop
                break
    return dict(
        x=x, fun=loss, grad=gradient, n_iter=n_iter, n_eval=n_eval, reason=reason
    )
