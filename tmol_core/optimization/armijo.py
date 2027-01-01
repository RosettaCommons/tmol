"""Segmented Armijo line search with shared native state transitions."""


def report_inaccurate_gradient(failed, trial, phi_trial, phi0, derphi0, execution):
    for p in execution.failed_indices(failed):
        step = float(trial[p])
        finite = (float(phi_trial[p]) - float(phi0[p])) / step if step else float("inf")
        print(
            "Inaccurate G! Segment=",
            p,
            " Step=",
            step,
            " Deriv=",
            float(derphi0[p]),
            " Finite=",
            finite,
        )


def armijo_linesearch_segmented(
    func,
    derphi0,
    old_fval,
    alpha0,
    searching,
    factor=0.5,
    sigma_decrease=0.1,
    sigma_increase=0.8,
    minstep=1e-6,
    *,
    execution,
    combine_checks=False,
):
    """Minimize ``f(xk + alpha * pk)`` per segment with Rosetta Armijo rules.

    Returns ``(accepted, phi_accepted, n_evals, status, trial_is_accepted)``.
    """
    phi0 = old_fval
    alpha = execution.start(searching, alpha0)
    phi, n_evals = func(alpha), 1
    accepted, phi_accepted, status, active = execution.classify(
        searching, alpha, phi, phi0, derphi0, sigma_increase, sigma_decrease
    )
    any_active = execution.any_true(active)
    while any_active:
        trial = execution.trial(status, alpha, accepted, factor)
        phi_trial = func(trial)
        n_evals += 1
        accepted, phi_accepted, status, failed, active = execution.update(
            status,
            trial,
            accepted,
            phi_accepted,
            phi,
            phi_trial,
            phi0,
            derphi0,
            sigma_decrease,
            minstep,
        )
        if combine_checks:
            any_failed, any_active = execution.decisions(failed, active)
        else:
            any_failed = execution.any_true(failed)
        if any_failed:
            report_inaccurate_gradient(
                failed, trial, phi_trial, phi0, derphi0, execution
            )
        alpha, phi = trial, phi_trial
        if not combine_checks:
            any_active = execution.any_true(active)
    # First-trial acceptance already evaluated the accepted step vector everywhere.
    at_accepted = n_evals == 1 or execution.equal(alpha, accepted)
    return accepted, phi_accepted, n_evals, status, at_accepted
