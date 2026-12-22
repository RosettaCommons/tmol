"""Cartesian torsions when either plane loses its orientation (#771)."""

import attr
import numpy as np
import pytest

from tmol_core.database.cartbonded import CartBondedDatabase, CartRes
from tmol_core.runtime import to_numpy
from . import pdb_pose


@pytest.fixture(
    params=[
        ("wildcard", "improper_parameters", ("CA", "+C", "N", "H")),
        ("TYR", "torsion_parameters", ("CB", "CG", "CD1", "HD1")),
        ("TYR", "hxltorsion_parameters", ("CE2", "CZ", "OH", "HH")),
    ],
    ids=["amide", "ring", "hydroxyl"],
)
def torsion(request, backend, ubq_pdb, default_database):
    """Isolate one real row so other restraints cannot mask its gradient."""
    pose = pdb_pose(backend, ubq_pdb, (57, 59))
    params = default_database.scoring.cartbonded.residue_params
    name, field, atoms = request.param
    (row,) = (
        r
        for r in getattr(params[name], field)
        if (r.atm1, r.atm2, r.atm3, r.atm4) == atoms
    )
    empty = CartRes((), (), (), (), ())
    selected = dict.fromkeys(params, empty)
    selected[name] = attr.evolve(empty, **{field: (row,)})
    cart = CartBondedDatabase.from_cartres_dict(selected)
    database = attr.evolve(
        default_database, scoring=attr.evolve(default_database.scoring, cartbonded=cart)
    )
    indices = []
    for atom in atoms:
        block = 0 if atom.startswith("+") else 1
        offset = int(pose.block_coord_offset[0, block])
        indices.append(offset + pose.block_type(0, block).atom_to_idx[atom.lstrip("+")])
    return pose, database, indices, row


def test_cartesian_torsion_collapse(backend, torsion):
    pose, database, indices, row = torsion
    module = backend.term_renderer("cartbonded", database, pose)()
    coords = to_numpy(pose.coords).copy()

    def score(x):
        return module(x)[row.type].sum()

    # Moving H off the axis by less than a float32 ulp at the shifted origin
    # can change the apparent dihedral by an arbitrary amount.
    for delta in (0.0, 1e-6, -1e-6):
        for shift in (0.0, [-37.3, 41.1, -45.2]):
            coords[0, indices] = (
                np.array([[0.5, 1.3, 0], [1.32, 0, 0], [0, 0, 0], [-1, delta, delta]])
                + shift
            )
            energy, grad = backend.scorer_value_and_grad(score, backend.array(coords))
            assert abs(energy) < 1e-6
            assert np.linalg.norm(grad) < 1e-3

    # Collapse the other plane, both planes, or the central bond.
    for points in (
        [[2, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0]],
        [[2, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0]],
        [[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]],
    ):
        coords[0, indices] = points
        energy, grad = backend.scorer_value_and_grad(score, backend.array(coords))
        assert energy == 0
        np.testing.assert_array_equal(grad, 0)


@pytest.mark.parametrize("block_pairs", [False, True])
def test_cartesian_torsion_gradient(backend, torsion, block_pairs):
    pose, database, indices, row = torsion
    module = backend.term_renderer(
        "cartbonded", database, pose, block_pairs=block_pairs
    )()
    coords = to_numpy(pose.coords).astype(np.float64)

    def score(x):
        return module(x)[row.type].sum()

    # Keep unit bond lengths and a -pi/4 dihedral. A transverse offset of
    # 0.05 gives a squared distance halfway through the taper, so each
    # affected plane independently halves the original Fourier energy.
    theta = -np.pi / 4
    full = row.k1 * (1 + np.cos(theta - row.phi1)) + row.k2 * (
        1 + np.cos(2 * theta - row.phi2)
    )
    with backend.double_precision():
        for a, b, fraction in (
            (1, 1, 1),
            # Away from the midpoint, q = 1/8 distinguishes smoothstep from a linear ramp.
            (0.025, 1, 11 / 256),
            (0.05, 1, 0.5),
            (1, 0.05, 0.5),
            (0.05, 0.05, 0.25),
        ):
            coords[0, indices] = [
                [1 + np.sqrt(1 - a * a), a, 0],
                [1, 0, 0],
                [0, 0, 0],
                [-np.sqrt(1 - b * b), b / np.sqrt(2), b / np.sqrt(2)],
            ]
            x = backend.array(coords)
            assert to_numpy(score(x)) == pytest.approx(fraction * full)
            backend.gradcheck(score, x, rtol=1e-6, atol=1e-6)
