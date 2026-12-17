"""Common checks on structures built from files or atom arrays."""

import numpy as np

from tmol_core.runtime import to_numpy


def assert_finite_score(backend, pose, database=None):
    sfxn = backend.api().beta2016_score_function(device=pose.device, param_db=database)
    energy, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(energy).all()
    assert np.isfinite(grad).all()


def assert_same_connections(actual, expected):
    np.testing.assert_array_equal(
        to_numpy(actual.inter_residue_connections),
        to_numpy(expected.inter_residue_connections),
        strict=True,
    )


def assert_same_pose(actual, expected):
    """Compare pose identity, ordered connections and single-precision coordinates."""
    np.testing.assert_array_equal(
        to_numpy(actual.block_type_ind), to_numpy(expected.block_type_ind), strict=True
    )
    assert_same_connections(actual, expected)
    np.testing.assert_allclose(
        to_numpy(actual.coords),
        to_numpy(expected.coords),
        rtol=1.3e-6,
        atol=1e-5,
        equal_nan=False,
        strict=True,
    )


def assert_same_energy(actual, expected):
    """Compare initial energies after reordering or reloading a structure."""
    np.testing.assert_allclose(
        to_numpy(actual),
        to_numpy(expected),
        atol=0.002,
        rtol=1e-5,
        equal_nan=False,
        strict=True,
    )
