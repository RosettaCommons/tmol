"""Shared CartBonded parameters and double-precision reference checks."""

import numpy as np

from tmol_core.runtime import to_numpy
from tmol_core.database.cartbonded import AngleGroup, ConnectionCartRes, LengthGroup


def peptide_record(pose):
    bts = [
        pose.packed_block_types.active_block_types[t]
        for t in pose.block_type_ind[0].tolist()
    ]
    assert len(bts) == 2 and bts[1].base_name != "PRO"
    return ConnectionCartRes(
        block_type1=bts[0].name,
        connection1="up",
        block_type2=bts[1].name,
        connection2="down",
        length_parameters=(LengthGroup("C", "+N", x0=1.43, K=317.0),),
        angle_parameters=(
            AngleGroup("CA", "C", "+N", x0=1.8, K=83.0),
            AngleGroup("O", "C", "+N", x0=1.9, K=91.0),
            AngleGroup("C", "+N", "+CA", x0=2.0, K=107.0),
            AngleGroup("C", "+N", "+H", x0=2.1, K=113.0),
        ),
        provenance="Synthetic harmonic constants for numerical validation; not a fitted force field",
    )


def assert_close(actual, expected, tolerance=1e-7):
    np.testing.assert_allclose(
        to_numpy(actual),
        to_numpy(expected),
        rtol=tolerance,
        atol=tolerance,
        strict=True,
        equal_nan=False,
    )


def check_gradients(
    backend, coords, score, reference, weights=None, *, energy_tol=1e-7, grad_tol=1e-7
):
    """Compare both channels and the coordinate gradient of their weighted sum."""
    if weights is not None:
        weights = backend.array(weights)
    values, grad = backend.scorer_value_and_grad(score, coords, weights=weights)
    expected, ref_grad = backend.scorer_value_and_grad(
        reference, coords, weights=weights
    )
    assert_close(values, expected, energy_tol)
    assert_close(grad, ref_grad, grad_tol)
    return expected


def harmonic(xp, xyz, row):
    """Match the float32 parameter tables even with double coordinates."""

    def norm(v):
        return (v * v).sum(-1) ** 0.5

    first = xyz(row.atm1) - xyz(row.atm2)
    if hasattr(row, "atm3"):
        second = xyz(row.atm3) - xyz(row.atm2)
        value = xp.acos((first * second).sum(-1) / (norm(first) * norm(second)))
    else:
        value = norm(first)
    target, force = float(np.float32(row.x0)), float(np.float32(row.K))
    return 0.5 * force * (value - target) ** 2


def connection_energies(xp, xyz, record):
    return xp.stack(
        [
            sum(harmonic(xp, xyz, row) for row in rows)
            for rows in (record.length_parameters, record.angle_parameters)
        ]
    )


def connection_reference(backend, pose, coords, record, pair=(0, 1)):
    blocks = [pose.block_type(0, i) for i in pair]
    offsets = to_numpy(pose.block_coord_offset[0])[list(pair)]

    def xyz(name):
        side = int(name.startswith("+"))
        return coords[
            0, offsets[side] + blocks[side].atom_to_idx[name.removeprefix("+")]
        ]

    return connection_energies(backend.xp, xyz, record)
