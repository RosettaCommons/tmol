"""Common checks on structures built from files or atom arrays."""

import numpy as np


def assert_finite_score(backend, pose, database=None):
    sfxn = backend.api().beta2016_score_function(device=pose.device, param_db=database)
    energy, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(energy).all()
    assert np.isfinite(grad).all()
