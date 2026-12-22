"""Independent reference for electrostatics in the unsmoothed distance range."""

import attr
import numpy as np

from tmol_core.database.context import _inject_residue_params


def isolated_charge_database(database, first_charge, residue="ALA", atom="CB"):
    elec = attr.evolve(
        database.scoring.elec,
        atom_charge_parameters=tuple(
            attr.evolve(row, charge=0.0)
            for row in database.scoring.elec.atom_charge_parameters
        ),
        atom_cp_reps_parameters=(),
    )
    zeroed = attr.evolve(database, scoring=attr.evolve(database.scoring, elec=elec))
    return _inject_residue_params(
        zeroed,
        [],
        partial_charges={
            residue + ":nterm": {atom: first_charge},
            residue + ":cterm": {atom: -0.4},
        },
    )


def coulomb(xp, delta, charge_product, params):
    # Promote stored float32 parameters to the double coordinate precision.
    def fp32(value):
        return float(np.float32(value))

    D, D0, S = [
        fp32(getattr(params, "elec_sigmoidal_die_" + name)) for name in ("D", "D0", "S")
    ]

    def potential(r):
        x = r * S
        dielectric = D - 0.5 * (D - D0) * (x * x + 2 * x + 2) * xp.exp(-x)
        return 1 / (r * dielectric)

    distance = xp.linalg.vector_norm(delta, axis=-1)
    cutoff = xp.asarray(fp32(params.elec_max_dis), dtype=distance.dtype)
    return 322.0637 * charge_product * (potential(distance) - potential(cutoff))


def assert_elec(backend, scorer, coords, reference):
    actual, grad = backend.scorer_value_and_grad(scorer, coords)
    expected, ref_grad = backend.scorer_value_and_grad(reference, coords)
    assert_coulomb_result(actual, grad, expected, ref_grad)


def assert_coulomb_result(actual, grad, expected, ref_grad):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert grad.shape == ref_grad.shape and grad.dtype == ref_grad.dtype
    # Native cutoff constants involve float32 intermediates even in double.
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-7, equal_nan=False)
    np.testing.assert_allclose(grad, ref_grad, rtol=1e-7, atol=1e-7, equal_nan=False)
