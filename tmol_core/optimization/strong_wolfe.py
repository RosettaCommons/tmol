"""Host L-BFGS/strong-Wolfe policy shared by ligand refinement executors.

Adapted from PyTorch torch/optim/lbfgs.py (BSD-3-Clause); copyright notices and
license are retained in PYTORCH_LICENSE. Scalar control, history updates and
stopping rules match the mature optimizer. Array operations remain compiled
backend primitives; this module imports neither framework nor NumPy.
"""

from math import isfinite

from .lbfgs import two_loop_direction


def _is_empty(array):
    size = getattr(array, "size", None)
    if isinstance(size, int):
        return size == 0
    numel = getattr(array, "numel", None)
    if callable(numel):
        return numel() == 0
    return len(array) == 0


def _is_finite_grad(execution, g):
    return _is_empty(g) or isfinite(float(execution.abs_max(g)))


def _is_finite_trial(execution, f_val, g_val, gtd_val):
    return (
        isfinite(f_val)
        and isfinite(float(gtd_val))
        and _is_finite_grad(execution, g_val)
    )


def _bracket_order(bracket_f, bracket_valid):
    if len(bracket_f) == 1:
        return 0, 0
    if not bracket_valid[1]:
        return 0, 1
    if not bracket_valid[0]:
        return 1, 0
    return (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)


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
    """Return value, gradient, step and evaluation count from bracket/zoom.

    ``obj_func(x, step, direction)`` evaluates one trial. ``max_ls`` counts
    refinement iterations after the initial evaluation, as in the mature
    optimizer. Frontends own objective validation and coordinate masks.
    """
    # ported from https://github.com/torch/optim/blob/master/lswolfe.lua
    g = execution.clone(g)
    f_new, g_new = obj_func(x, t, d)
    ls_func_evals = 1
    gtd_new = execution.dot(g_new, d)

    # bracket an interval containing a point satisfying the Wolfe criteria
    v0 = isfinite(f) and isfinite(float(gtd))
    t_prev, f_prev, g_prev, gtd_prev, v_prev = 0, f, g, gtd, v0
    done = False
    ls_iter = 0
    while ls_iter < max_ls:
        trial_ok = isfinite(f_new) and isfinite(float(gtd_new))
        armijo_fail = (
            not trial_ok
            or not (f_new <= f + c1 * t * gtd)
            or (ls_iter > 1 and not (f_new < f_prev))
        )
        if not armijo_fail and abs(gtd_new) <= -c2 * gtd:
            bracket = [t]
            bracket_f = [f_new]
            bracket_g = [g_new]
            bracket_valid = [True]
            done = True
            break
        if armijo_fail or gtd_new >= 0:
            bracket = [t_prev, t]
            bracket_f = [f_prev, f_new]
            bracket_g = [g_prev, execution.clone(g_new)]
            bracket_gtd = [gtd_prev, gtd_new]
            bracket_valid = [v_prev, trial_ok]
            break

        # interpolate
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic_interpolate(
            execution,
            t_prev,
            f_prev,
            gtd_prev,
            t,
            f_new,
            gtd_new,
            bounds=(min_step, max_step),
        )

        # next step
        t_prev = tmp
        f_prev = f_new
        g_prev = execution.clone(g_new)
        gtd_prev = gtd_new
        v_prev = trial_ok
        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = execution.dot(g_new, d)
        ls_iter += 1

    # reached max number of iterations?
    if ls_iter >= max_ls:
        bracket = [0, t]
        bracket_f = [f, f_new]
        bracket_g = [g, g_new]
        bracket_valid = [
            v0 and _is_finite_grad(execution, g),
            _is_finite_trial(execution, f_new, g_new, gtd_new),
        ]

    # zoom phase: refine the bracket until Wolfe conditions hold
    insuf_progress = False
    low_pos, high_pos = _bracket_order(bracket_f, bracket_valid)
    if not done and ls_iter < max_ls:
        d_norm = execution.abs_max(d)
    while not done and ls_iter < max_ls:
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break

        t = _cubic_interpolate(
            execution,
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
        )

        # Guard against interpolation stalling near a bracket boundary.
        b_lo, b_hi = (
            (bracket[0], bracket[1])
            if bracket[0] <= bracket[1]
            else (bracket[1], bracket[0])
        )
        eps = 0.1 * (b_hi - b_lo)
        if min(b_hi - t, t - b_lo) < eps:
            if insuf_progress or t >= b_hi or t <= b_lo:
                t = b_hi - eps if abs(t - b_hi) < abs(t - b_lo) else b_lo + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False

        f_new, g_new = obj_func(x, t, d)
        ls_func_evals += 1
        gtd_new = execution.dot(g_new, d)
        ls_iter += 1

        trial_ok = isfinite(f_new) and isfinite(float(gtd_new))
        if (
            not trial_ok
            or not (f_new <= f + c1 * t * gtd)
            or not (f_new < bracket_f[low_pos])
        ):
            pos, reorder = high_pos, True
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos] = bracket[low_pos]
                bracket_f[high_pos] = bracket_f[low_pos]
                bracket_g[high_pos] = bracket_g[low_pos]
                bracket_gtd[high_pos] = bracket_gtd[low_pos]
                bracket_valid[high_pos] = bracket_valid[low_pos]
            pos, reorder = low_pos, False

        bracket[pos] = t
        bracket_f[pos] = f_new
        bracket_g[pos] = execution.clone(g_new)
        bracket_gtd[pos] = gtd_new
        bracket_valid[pos] = trial_ok
        if reorder:
            low_pos, high_pos = _bracket_order(bracket_f, bracket_valid)

    return bracket_f[low_pos], bracket_g[low_pos], bracket[low_pos], ls_func_evals


class _HostTwoLoop:
    def __init__(self, execution):
        self.dot = execution.dot
        self.add_scaled = execution.add_scaled

    @staticmethod
    def zero_coefficients(inverse_curvatures):
        return [None] * len(inverse_curvatures)

    @staticmethod
    def set_coefficient(coefficients, index, value):
        coefficients[index] = value
        return coefficients

    @staticmethod
    def fori_loop(start, stop, body, state):
        for index in range(start, stop):
            state = body(index, state)
        return state


def _record_curvature(execution, old_dirs, old_steps, rho, history_size, y, s, scale):
    ys = execution.dot(y, s)
    if ys > 1e-10 and isfinite(ys):
        yy = execution.dot(y, y)
        if yy > 0 and isfinite(yy):
            new_scale = ys / yy
            if isfinite(new_scale):
                if len(old_dirs) == history_size:
                    old_dirs.pop(0)
                    old_steps.pop(0)
                    rho.pop(0)
                old_dirs.append(y)
                old_steps.append(s)
                rho.append(1.0 / ys)
                return new_scale
    return scale


def _make_two_loop(execution):
    two_loop = getattr(execution, "two_loop", None)
    if two_loop is not None:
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
    """Minimize one flat real coordinate array with mature strong-Wolfe policy.

    ``value_and_grad(x)`` returns a scalar objective and a same-shaped gradient.
    Execution supplies clone, dot, add_scaled(x,y,alpha), abs_max, abs_sum and
    sqrt. Reductions return backend scalars to preserve input precision. Neither
    execution nor the callback may mutate supplied arrays; add_scaled returns
    x + alpha*y with the backend's native scaled-add semantics.

    Defaults retain the mature stopping order and evaluation budget. Pass
    ``max_eval=float("inf")`` for no total evaluation limit, and
    ``tolerance_change=None`` to disable absolute loss/step/directional stops.
    ``line_search_max_iter`` caps objective evaluations per line search.
    ``relative_loss_tolerance`` optionally tests twice the absolute loss change
    against the tolerance times the sum of absolute losses plus 1e-10.
    ``accepted_step(iteration, x, value, gradient)`` observes
    each accepted update before stopping checks; it must not mutate arrays.
    An optional execution.two_loop hook accepts gradient, chronological steps,
    differences, inverse curvatures and scale; compiled adapters should call
    the shared two_loop_direction recurrence with their storage/loop executor.
    """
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
    n_eval, n_iter = 1, 0
    reason = "max_iter"
    old_dirs, old_steps, rho = [], [], []
    previous_gradient = direction = step = step_vec = None
    scale = 1
    compute_direction = _make_two_loop(execution)

    def evaluate(base, alpha, search_dir):
        value, grad = value_and_grad(execution.add_scaled(base, search_dir, alpha))
        return float(value), grad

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
            previous_gradient = execution.clone(gradient)
            previous_loss = loss
            gtd = execution.dot(gradient, direction)
            if tolerance_change is not None and gtd > -tolerance_change:
                reason = "directional_derivative"
                break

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
                    max_eval - n_eval
                    if line_search_max_iter is None
                    else min(max_eval - n_eval, line_search_max_iter - 1)
                ),
            )
            x = execution.add_scaled(x, direction, step)
            n_eval += evaluations
            step_vec = grad_max = None
            if relative_loss_tolerance is not None and step == 0:
                grad_max = execution.abs_max(gradient)
                if grad_max > tolerance_grad:
                    # Exhausting the search without a descent step is not
                    # relative convergence. Keep the default stopping order.
                    reason = "line_search_failed"
                    break
            if accepted_step is not None:
                accepted_step(n_iter, x, loss, gradient)
            # Preserve the mature stopping order, including the evaluation
            # budget checked after a completed line search.
            if n_iter == max_iter:
                reason = "max_iter"
                break
            if n_eval >= max_eval:
                reason = "max_eval"
                break
            if (
                execution.abs_max(gradient) if grad_max is None else grad_max
            ) <= tolerance_grad:
                reason = "gradient_tolerance"
                break
            if tolerance_change is not None:
                step_vec = direction * step
                if execution.abs_max(step_vec) <= tolerance_change:
                    reason = "step_tolerance"
                    break
                if abs(loss - previous_loss) < tolerance_change:
                    reason = "loss_tolerance"
                    break
            if relative_loss_tolerance is not None and 2 * abs(
                loss - previous_loss
            ) <= relative_loss_tolerance * (abs(loss) + abs(previous_loss) + 1e-10):
                reason = "relative_loss_tolerance"
                break
    return dict(
        x=x, fun=loss, grad=gradient, n_iter=n_iter, n_eval=n_eval, reason=reason
    )
