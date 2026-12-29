"""Mature per-segment L-BFGS policy shared by numerical executors."""

from .setup import SegmentedLBFGSSetup


class SegmentedLBFGSPolicy(SegmentedLBFGSSetup):
    """Execution-independent optimizer orchestration; not a public optimizer."""

    def _curvature_update(self, ctx):
        y = ctx.flat_grad - ctx.prev_flat_grad
        s = ctx.x - ctx.x_ref
        return y, s, self._seg_sum(y * s) > 1e-6

    def _search_prep(self, ctx):
        searching = ctx.gtd_seg < 0
        if getattr(ctx, "any_inactive", True):
            searching = ~self._inactive(ctx) & searching
        return searching, self._cap_step(ctx.t / 0.5, 1.0)

    def _record_failures(self, ctx, failed):
        ctx.stalled |= failed & ctx.was_reset
        ctx.needs_reset |= failed & ~ctx.was_reset
        if getattr(ctx, "any_was_reset", True):
            ctx.any_inactive = True

    def _apply_restart(self, ctx):
        reset_elem = self._per_element(ctx.needs_reset)
        ctx.d = self._copy(ctx.d, self._where(reset_elem, -ctx.flat_grad, ctx.d))
        ctx.x_ref = self._where(reset_elem, ctx.x, ctx.x_ref)
        ctx.needs_reset = self._zero(ctx.needs_reset)

    def _compute_search_direction(self, ctx):
        """L-BFGS update + two-loop recursion. Returns True if d is steepest descent."""
        flat_grad, d = ctx.flat_grad, ctx.d
        if ctx.state["n_iter"] == 1:
            ctx.d = self._steepest_direction(d, flat_grad)
            ctx.history_start = ctx.history_count = 0
            if not getattr(ctx, "fresh_history", False):
                ctx.old_dirs_mat = self._zero(ctx.old_dirs_mat)
                ctx.old_stps_mat = self._zero(ctx.old_stps_mat)
            ctx.fresh_history = False
            steepest = True
        else:
            y, s, keep = self._curvature_update(ctx)
            if self._any_true(keep):
                if ctx.history_count < ctx.history_size:
                    idx = ctx.history_count
                    ctx.history_count += 1
                else:
                    idx = ctx.history_start
                    ctx.history_start = (ctx.history_start + 1) % ctx.history_size
                self._write_history(ctx, idx, y, s, keep)
            steepest = ctx.history_count == 0
            ctx.d = (
                self._steepest_direction(d, flat_grad)
                if steepest
                else self._history_direction_for(ctx)
            )
        self._restart_failed_segments(ctx)
        self._freeze_converged(ctx)
        return steepest

    def _history_direction_for(self, ctx):
        m = ctx.history_count
        return self._history_direction(ctx, ctx.old_dirs_mat[:m], ctx.old_stps_mat[:m])

    def _restart_failed_segments(self, ctx):
        if not ctx.any_needs_reset:
            if ctx.any_was_reset:
                ctx.was_reset = self._zero(ctx.was_reset)
                ctx.any_was_reset = False
            return
        ctx.was_reset = self._copy(ctx.was_reset, ctx.needs_reset)
        ctx.any_was_reset = True
        self._reset_history(ctx)
        self._apply_restart(ctx)
        ctx.any_needs_reset = False

    def _inactive(self, ctx):
        return ctx.converged | ctx.stalled

    def _freeze_converged(self, ctx):
        if ctx.any_inactive:
            ctx.d = self._freeze_direction(
                ctx.d, self._per_element(~self._inactive(ctx))
            )

    def _directional_derivative(self, ctx, correct=True):
        """Compute and cache the directional derivative g . d per segment."""
        flat_grad, d = ctx.flat_grad, ctx.d
        gd = flat_grad * d
        gtd_seg = self._seg_sum(gd)
        if correct:
            active = (
                ~self._inactive(ctx) if getattr(ctx, "any_inactive", True) else None
            )
            for check in (1, 2):
                bad = gtd_seg > -1e-5
                if active is not None:
                    bad = bad & active
                if not self._any_true(bad):
                    break
                repaired = d * -self._sign(gd) if check == 1 else -flat_grad
                d = ctx.d = self._copy(
                    d, self._where(self._per_element(bad), repaired, d)
                )
                gd = flat_grad * d
                gtd_seg = self._seg_sum(gd)
        ctx.gtd_seg = gtd_seg

    def _search_steps(self, func, slope, baseline, start, searching):
        accepted, value, evals, status, at_accepted = self._line_search(
            func, slope, baseline, start, searching, minstep=self._minstep
        )
        next_step, failed = self._finalize_search(
            status, slope, accepted, start, searching, self._minstep
        )
        return accepted, value, evals, at_accepted, next_step, failed

    def _segment_line_search(self, ctx, linefn_vec):
        searching, start = self._search_prep(ctx)
        accepted, phi_accepted, ctx.ls_evals, trial_is_accepted, ctx.t, failed = (
            self._search_steps(
                linefn_vec, ctx.gtd_seg, ctx.prev_loss_vec, start, searching
            )
        )
        if not trial_is_accepted:
            self._update_trial(ctx, accepted)
        if self.value_only_line_search:
            ctx.closure()
            ctx.loss_vec = phi_accepted
        else:
            if not trial_is_accepted:
                ctx.closure()
            ctx.loss_vec = self._last_loss_vec
        ctx.loss = self._total_loss(ctx.loss_vec) if self.verbose else None

        any_failed = False if ctx.ls_evals == 1 else self._any_true(failed)
        if any_failed:
            self._record_failures(ctx, failed)
        ctx.any_needs_reset = any_failed

    def _small_energy_step(self, ctx):
        dE = self._abs(ctx.loss_vec - ctx.prev_loss_vec)
        small = dE <= ctx.atol if ctx.atol is not None else None
        if ctx.rtol is not None:
            abs_loss, abs_prev = self._abs(ctx.loss_vec), self._abs(ctx.prev_loss_vec)
            large = (abs_loss >= 1.0) | (abs_prev >= 1.0)
            half_dE = self._abs(0.5 * ctx.loss_vec - 0.5 * ctx.prev_loss_vec)
            half_sum = 0.5 * abs_loss + 0.5 * abs_prev
            rdiff_large = 2.0 * (half_dE / (half_sum + 0.5e-10))
            rdiff_small = (2.0 * dE) / (abs_loss + abs_prev + 1e-10)
            r_small = self._where(large, rdiff_large, rdiff_small) <= ctx.rtol
            small = r_small if small is None else (small | r_small)
        return small

    def _update_convergence(self, ctx):
        has_energy_tol = ctx.atol is not None or ctx.rtol is not None
        any_needs_reset = getattr(ctx, "any_needs_reset", True)
        if ctx.gradtol is None and not has_energy_tol and not any_needs_reset:
            if ctx.prev_loss_vec is not None:
                ctx.small_steps = self._zero(ctx.small_steps)
            return self._count_true(self._inactive(ctx))
        max_grad = self._seg_amax(self._abs(ctx.flat_grad))
        finite_state = self._isfinite(ctx.loss_vec) & self._isfinite(max_grad)
        newly_converged = small_grad = None
        if ctx.gradtol is not None:
            small_grad = max_grad <= ctx.gradtol
            if not has_energy_tol:
                newly_converged = small_grad
            elif any_needs_reset:
                newly_converged = ctx.needs_reset & small_grad
        if ctx.prev_loss_vec is not None:
            if has_energy_tol:
                counted = self._where(
                    self._small_energy_step(ctx), ctx.small_steps + 1, 0
                )
                if any_needs_reset:
                    counted = self._where(ctx.needs_reset, ctx.small_steps, counted)
                ctx.small_steps = self._copy(ctx.small_steps, counted)
                del counted
                energy_conv = ctx.small_steps >= ctx.patience
            elif any_needs_reset:
                ctx.small_steps = self._copy(
                    ctx.small_steps, self._where(ctx.needs_reset, ctx.small_steps, 0)
                )
                energy_conv = ctx.small_steps >= ctx.patience
            else:
                ctx.small_steps = self._zero(ctx.small_steps)
                energy_conv = None
            if energy_conv is not None:
                if small_grad is not None:
                    energy_conv = energy_conv & small_grad
                newly_converged = (
                    energy_conv
                    if newly_converged is None
                    else (newly_converged | energy_conv)
                )
        if newly_converged is not None:
            ctx.converged |= newly_converged & finite_state & ~ctx.stalled
        return self._count_true(self._inactive(ctx))

    def _check_segment_convergence(self, ctx, n_iter):
        if ctx.fixed_iterations:
            return False
        n_done = self._update_convergence(ctx)
        ctx.any_inactive = n_done != 0
        if self.verbose:
            n_stalled = self._count_true(ctx.stalled)
            print(
                f"  iter {n_iter:4d}  E={ctx.loss:.6f}"
                f"  evals={ctx.ls_evals}"
                f"  done={n_done}/{self._n_segments}"
                + (f"  stalled={n_stalled}" if n_stalled else "")
            )
        return n_done == self._n_segments

    def step(self, closure, value_only_closure=None):
        """Run the full LBFGS minimization trajectory and return the initial loss."""
        closure = self._wrap_closure(closure)
        if self.value_only_line_search:
            if value_only_closure is None:
                raise ValueError(
                    "value_only_closure is required when value_only_line_search "
                    "is enabled"
                )
            line_search_closure = self._wrap_closure(value_only_closure)
        else:
            line_search_closure = closure
        return self._run_step_loop(
            self._step_setup(closure), closure, line_search_closure
        )

    def _run_step_loop(self, ctx, closure, line_search_closure):
        if not getattr(ctx, "fresh_history", False):
            ctx.any_inactive = self._any_true(self._inactive(ctx))

        def linefn(alpha_vec):
            self.ls_func_evals += 1
            self._update_trial(ctx, alpha_vec)
            line_search_closure()
            return self._last_loss_vec

        current_evals, n_iter = 1, 0
        while n_iter < ctx.max_iter:
            n_iter += 1
            ctx.state["n_iter"] += 1
            done, step_evals = self._step_iteration(ctx, linefn, n_iter)
            current_evals += step_evals
            if done:
                break

        if self.verbose:
            grad = ctx.flat_grad
            peak = float(self._abs(grad).max()) if len(grad) else 0.0
            converged = (
                "unchecked"
                if ctx.fixed_iterations or not n_iter
                else f"{self._count_true(ctx.converged)}/{self._n_segments}"
            )
            print(
                f"  LBFGS_Armijo done: {n_iter} iters,"
                f" {current_evals} func evals, E={ctx.loss:.4f}"
                f"  max_grad={peak:.6g}  gradtol={ctx.gradtol}"
                f"  converged={converged}"
                f"  stalled={self._count_true(ctx.stalled)}"
            )

        ctx.state.update((name, getattr(ctx, name)) for name in self._step_fields)
        return ctx.orig_loss

    def _step_iteration(self, ctx, linefn, n_iter):
        steepest = self._compute_search_direction(ctx)
        ctx.prev_flat_grad = (
            self._clone(ctx.flat_grad)
            if ctx.prev_flat_grad is None
            else self._copy(ctx.prev_flat_grad, ctx.flat_grad)
        )
        ctx.prev_loss_vec = ctx.loss_vec
        if ctx.state["n_iter"] == 1:
            ctx.t = self._initial_step(ctx.x, ctx.lr)
        self._directional_derivative(ctx, correct=not steepest)

        self.ls_func_evals = 0
        ctx.x_backup = self._copy(ctx.x_backup, ctx.x)
        self._segment_line_search(ctx, linefn)
        ctx.flat_grad = self._current_gradient(ctx)

        step_evals = self.ls_func_evals + int(self.value_only_line_search)
        ctx.state["func_evals"] += step_evals
        return self._check_segment_convergence(ctx, n_iter), step_evals
