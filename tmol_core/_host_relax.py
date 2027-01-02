"""Cartesian FastRelax on a single NumPy host pose."""

from dataclasses import replace

import numpy as np

from tmol_core._native import CpuPlan
from tmol_core.optimization._host import minimize_cartesian
from tmol_core.pack._host import PreparedDunbrackSampler
from tmol_core.pack.annealing import cpu_seed_stream, search_seed
from tmol_core.relax import (
    _improved_score,
    _relax_steps,
    _run_relax_cycles,
    _validate_repeats,
)
from tmol_core.scoring._host import prepare_score
from tmol_core.scoring.plan import PLAN_WEIGHT_SLOT


def fast_relax(
    pose, database, host, *, seed, max_iter, num_repeats=2, schedule=None, offload=None
):
    """Run the shared ramp and acceptance policy with Dunbrack and strong Wolfe.

    The host task retains the current rotamer at each position. This private
    path uses Cartesian coordinates and the default repacking palette.
    """
    _validate_repeats(num_repeats)
    steps = _relax_steps(schedule, False, False)
    if pose.coords.shape[0] != 1 or pose.coords.dtype != np.float32:
        raise ValueError("host relaxation requires one float32 pose")
    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")
    rng = cpu_seed_stream(search_seed(seed))
    if not num_repeats:
        return replace(pose, coords=pose.coords.copy())
    layout = task = prepared = None

    def prepare(current):
        nonlocal layout, task, prepared
        if layout is not current.block_type_ind:
            prepared = prepare_score(current, database, host, offload=offload)
            layout = current.block_type_ind
            task = None
        return prepared

    def objective(current):
        with CpuPlan(host, prepare(current)) as score:
            return score(current.coords)

    slot = PLAN_WEIGHT_SLOT["fa_ljrep"]
    repulsion = float(prepare(pose).inputs[1][slot])

    def stage(current, pack_frac, min_frac, _constraints, rtol, _last):
        nonlocal task
        prepare(current)
        if task is None:
            task = PreparedDunbrackSampler(current, database, host)
        packed = task._pack(
            current.coords,
            rng,
            include_current=True,
            fa_rep_weight=repulsion * pack_frac,
            offload=offload,
        )
        # Share topology and tables across stages. Only the small vector of
        # weights is private to the minimization, keeping acceptance unscaled.
        plan = prepare(packed)
        xyz, weights, *tables = plan.inputs
        scaled = weights.copy()
        scaled[slot] = repulsion * min_frac
        step = plan._replace(inputs=(xyz, scaled, *tables))
        with CpuPlan(host, step) as score:
            result = minimize_cartesian(
                score, packed.coords, max_iter=max_iter, relative_loss_tolerance=rtol
            )
        return replace(packed, coords=result["x"])

    def accept(best, best_score, candidate):
        energy = objective(candidate)
        if _improved_score(np.isfinite, energy, best_score).item():
            return candidate, energy
        return best, best_score

    initial = replace(pose, coords=pose.coords.copy())
    return _run_relax_cycles(
        initial, objective(initial), steps, num_repeats, stage, accept
    )
