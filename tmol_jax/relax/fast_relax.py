"""JAX FastRelax entrypoints over shared ``tmol_core.relax``."""

import jax
import numpy as np

from tmol_core.relax import (
    CartesianRelaxMinimizer,
    KinematicRelaxMinimizer,
    fast_relax as _shared_fast_relax,
)
from tmol_jax.pack.packing import _new_seed_stream, _pack_rotamers, _seed_value

DefaultCartesianMinimizer = CartesianRelaxMinimizer
DefaultKinematicMinimizer = KinematicRelaxMinimizer


class _JaxRelaxExecution:
    synchronize = staticmethod(lambda pose: pose.coords.block_until_ready())

    def __init__(self, seed):
        self.seed, self.seed_states = seed, {}

    def pack(self, pose, sfxn, task, verbose):
        if pose.device not in self.seed_states:
            self.seed_states[pose.device] = _new_seed_stream(pose.device, self.seed)
        return _pack_rotamers(
            pose, sfxn, task, self.seed, None, None, self.seed_states[pose.device]
        )


def fast_relax(
    pose_stack,
    sfxn,
    *,
    seed=None,
    minimizer=None,
    packer_palette=None,
    task_operations=None,
    schedule=None,
    num_repeats=2,
    ramp_constraints=None,
    release_between_stages=True,
    verbose=False,
):
    """Execute shared FastRelax with native packing and a JAX minimizer."""
    seed = _seed_value(int(np.random.PCG64().random_raw()) if seed is None else seed)
    if isinstance(pose_stack.coords, jax.core.Tracer):
        raise TypeError("FastRelax requires eager discrete packing")
    with jax.default_device(pose_stack.device):
        return _shared_fast_relax(
            pose_stack,
            sfxn,
            minimizer=minimizer,
            packer_palette=packer_palette,
            execution=_JaxRelaxExecution(seed),
            task_operations=task_operations,
            num_repeats=num_repeats,
            ramp_constraints=ramp_constraints,
            schedule=schedule,
            release_between_stages=release_between_stages,
            verbose=verbose,
        )
