"""Independent differentiable reference, including the mixed D/L distribution.

Rosetta reference: FullatomDisulfideParams13 and score_this_disulfide at
RosettaCommons/rosetta commit de92a3c0dea8a010d372a22025e3e50bd4e2f33f.
The active frontend differentiates the reference energy independently of
Rosetta's hand-written derivative and TMol's native geometry helpers.

The fixed fixture goldens use the same published equations and parameter
transport on a stereochemically valid L-Cys/D-Cys derivative of 6DMZ.
"""

import math

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.data import data_path
from tmol_core.runtime import to_numpy
from . import single_term

HETEROCHIRAL_FIXTURE_ENERGY = -0.048889146701669
HETEROCHIRAL_FIXTURE_GRADIENT = [
    [0.102060312346924, -0.092600399961500, -0.038244373611303],
    [-0.395890114169443, -0.190899749054175, 1.451954166735129],
    [0.558988915318207, -3.399978105855607, 0.284000105062732],
    [0.769694691688294, 3.781729149220900, -2.078569436316526],
    [-0.960205509336605, -0.159923409938581, 0.436488847067119],
    [-0.074648295847377, 0.061672515588964, -0.055629308937151],
]


def scoring_atoms(pose):
    atoms = []
    for i, names in enumerate((("CA", "CB", "SG"), ("SG", "CB", "CA"))):
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, i])]
        start = int(pose.block_coord_offset[0, i])
        atoms.extend(start + bt.atom_to_idx[n] for n in names)
    return atoms


def pose_for(backend, pair, reverse=False, mirror=False):
    array = pdbx.get_structure(
        pdbx.CIFFile.read(data_path("ncaa_fixtures/6dmz_mod_l.cif")),
        model=1,
        include_bonds=True,
    )
    residues = [array[array.res_id == r].copy() for r in (3, 47)]
    for i, residue in enumerate(residues):
        residue.res_name[:] = "DCY" if pair[i] == "d" else "CYS"
        residue.chain_id[:] = chr(ord("A") + i)
        if mirror:
            residue.coord *= -1
    if reverse:
        residues.reverse()
    pose = backend.api().pose_stack_from_atom_array(
        struc.concatenate(residues), device=backend.device, optimize_hydrogens=False
    )
    return pose, scoring_atoms(pose)


def dihedral(xp, a, b, c, d):
    axis = c - b
    axis = axis / xp.linalg.norm(axis)
    left = a - b
    right = d - c
    left = left - xp.dot(left, axis) * axis
    right = right - xp.dot(right, axis) * axis
    return xp.atan2(xp.dot(xp.linalg.cross(axis, left), right), xp.dot(left, right))


def angle(xp, a, b, c):
    x, y = a - b, c - b
    return xp.atan2(xp.linalg.norm(xp.linalg.cross(x, y)), xp.dot(x, y))


def reference(backend, coords, pair, params):
    xp = backend.xp
    ca1, cb1, s1, s2, cb2, ca2 = coords

    # Parameter transport uses float32 before the scoring module is cast.
    def p(n):
        return float(np.float32(getattr(params, n)))

    floor = math.exp(-20)
    z = (xp.linalg.norm(s1 - s2) - p("d_location")) / p("d_scale")
    energy = -p("shift") + p("wt_len") * (
        z**2 / 2 - xp.log(backend.erfc(-p("d_shape") * z / math.sqrt(2)) + floor)
    )
    for value in (angle(xp, cb1, s1, s2), angle(xp, cb2, s2, s1)):
        energy = energy + p("wt_ang") * (
            -p("a_logA") - p("a_kappa") * xp.cos(value - p("a_mu"))
        )

    def mixture(value, prefix, count, sign=1):
        terms = [
            xp.exp(
                p(f"{prefix}_logA{i}")
                + p(f"{prefix}_kappa{i}") * xp.cos(value - sign * p(f"{prefix}_mu{i}"))
            )
            for i in range(1, count + 1)
        ]
        return -xp.log(sum(terms) + floor)

    mixed = pair[0] != pair[1]
    energy = energy + p("wt_dih_ss") * mixture(
        dihedral(xp, cb1, s1, s2, cb2),
        "dss_mixed" if mixed else "dss",
        2,
        -1 if not mixed and pair[0] == "d" else 1,
    )
    for i, value in enumerate(
        (dihedral(xp, ca1, cb1, s1, s2), dihedral(xp, ca2, cb2, s2, s1))
    ):
        energy = energy + p("wt_dih_cs") * mixture(
            value, "dcs", 3, -1 if pair[i] == "d" else 1
        )
    return energy


@pytest.fixture
def disulfide(api, default_database, device, backend):
    with backend.double_precision():
        yield single_term(api, default_database, device, "disulfide")


def _check(actual, expected, tolerance):
    np.testing.assert_allclose(
        actual, expected, atol=tolerance, rtol=tolerance, strict=True, equal_nan=False
    )


def _energy_and_gradient(backend, score, pose, atoms):
    coords = backend.array(to_numpy(pose.coords), np.float64)
    whole = score.render_whole_pose_scoring_module(pose)
    energy, grad = backend.scorer_value_and_grad(whole, coords)
    assert energy.dtype == grad.dtype == np.float64
    return energy.sum(), grad[0, atoms]


def test_heterochiral_fixture_matches_rosetta_goldens(backend, disulfide):
    array = pdbx.get_structure(
        pdbx.CIFFile.read(data_path("disulfide/6dmz_3_47_ld.cif")),
        model=1,
        include_bonds=True,
    )
    pose = backend.api().pose_stack_from_atom_array(
        array, device=backend.device, optimize_hydrogens=False
    )
    block_types = [
        pose.packed_block_types.active_block_types[int(i)]
        for i in pose.block_type_ind[0]
    ]
    assert [bt.properties.polymer.sidechain_chirality for bt in block_types] == [
        "l",
        "d",
    ]

    energy, gradient = _energy_and_gradient(
        backend, disulfide, pose, scoring_atoms(pose)
    )
    np.testing.assert_allclose(
        energy, HETEROCHIRAL_FIXTURE_ENERGY, atol=3e-6, rtol=3e-6
    )
    np.testing.assert_allclose(
        gradient, HETEROCHIRAL_FIXTURE_GRADIENT, atol=6e-5, rtol=4e-5
    )


@pytest.mark.parametrize("pair", ["ll", "ld", "dd"])
def test_energy_and_both_native_gradient_paths_match_reference(
    pair, backend, disulfide, default_database
):
    pose, atoms = pose_for(backend, pair)
    xyz = to_numpy(pose.coords).astype(np.float64)
    direction = xyz[0, atoms[3]] - xyz[0, atoms[2]]
    xyz[0, atoms[3]] = xyz[0, atoms[2]] + 2.05 * direction / np.linalg.norm(direction)
    coords = backend.array(xyz)
    params = default_database.scoring.disulfide.global_parameters
    indices = backend.array(atoms, np.int32)

    def evaluate(x):
        return reference(backend, x[0, indices], pair, params)

    expected, expected_grad = backend.scorer_value_and_grad(evaluate, coords)
    whole = disulfide.render_whole_pose_scoring_module(pose)
    actual, grad = backend.scorer_value_and_grad(whole, coords)
    _check(actual.sum(), expected, 2e-6)
    _check(grad, expected_grad, 3e-5)

    # Asymmetric weights distinguish the upper triangle in the separate backward kernel.
    blocks = disulfide.render_block_pair_scoring_module(pose)
    weights = backend.array([[0.0, 0.7], [1.9, 0.0]], np.float32)

    def weighted(x):
        return (blocks(x) * weights).sum()

    value, grad = backend.scorer_value_and_grad(weighted, coords)
    _check(value, expected * 0.7, 3e-6)
    _check(grad, expected_grad * 0.7, 4e-5)


@pytest.mark.parametrize("pair", ["ll", "ld"])
def test_energy_and_gradient_are_permutation_and_mirror_invariant(
    pair, backend, disulfide
):
    results = []
    mirror_pair = pair.translate(str.maketrans("ld", "dl"))
    for current, reverse, mirror in (
        (pair, False, False),
        (pair, True, False),
        (mirror_pair, False, True),
    ):
        pose, atoms = pose_for(backend, current, reverse, mirror)
        energy, gradient = _energy_and_gradient(backend, disulfide, pose, atoms)
        if reverse:
            gradient = gradient[::-1]
        if mirror:
            gradient = -gradient
        results.append((energy, gradient))
    for energy, gradient in results[1:]:
        _check(energy, results[0][0], 3e-5)
        _check(gradient, results[0][1], 5e-5)
