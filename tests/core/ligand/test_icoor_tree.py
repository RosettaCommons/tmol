"""The atom tree and internal coordinates TMol builds residue types from."""

import biotite.structure.info as info
import numpy as np
import pytest
from atomworks.experimental.protonation.geometry import build_coordinates

from tests.data import data_path
from tmol_core.chemical.icoor_tree import (
    _build_atom_tree,
    _find_root_atom,
    _icoor_geometry_from_coords,
    _signed_dihedral_angle,
)
from tmol_core.ligand import load_params_file
from tmol_core.ligand._registry import _build_cartbonded_params


@pytest.mark.parametrize("res_name", ["HEM", "TRP", "ARG", "ATP", "PRO", "TYR"])
def test_a_structure_survives_the_internal_coordinate_round_trip(res_name):
    atoms = info.residue(res_name)
    bonds = [(int(i), int(j)) for i, j, _ in atoms.bonds.as_array()]
    heavy = atoms.element != "H"
    order, parent, grandparents = _build_atom_tree(
        len(atoms), bonds, heavy, _find_root_atom(atoms.coord, bonds, heavy)
    )
    geometry = _icoor_geometry_from_coords(atoms.coord, order, parent, grandparents)

    rebuilt = np.full_like(atoms.coord, np.nan, dtype=np.float64)
    rebuilt[order[:3]] = atoms.coord[order[:3]]
    for position, index in enumerate(order[3:], start=3):
        gp, ggp = grandparents[index]
        assert len({index, parent[index], gp, ggp}) == 4
        rebuilt[index] = build_coordinates(
            rebuilt[parent[index]], rebuilt[gp], rebuilt[ggp], geometry[position]
        )

    np.testing.assert_allclose(rebuilt, atoms.coord, atol=1e-4)


@pytest.mark.parametrize("bend", [0.0, 1e-5, -1e-5])
def test_linear_reference_preserves_small_bends_and_next_bond(bend):
    from tmol_core.chemical.ideal_coords import _build_coords_from_icoors

    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, bend, 0], [2, 1, 0]], np.float32)
    order, parent, grandparents = _build_atom_tree(
        4, [(0, 1), (1, 2), (2, 3)], [True] * 4, 0
    )
    geometry = _icoor_geometry_from_coords(xyz, order, parent, grandparents)
    assert geometry[2, 1] == pytest.approx(abs(bend), abs=1e-10)

    ancestors = np.array([(parent[i], *grandparents[i]) for i in order])
    rebuilt = _build_coords_from_icoors(ancestors, geometry[:, ::-1])

    # A straight reference sets no preferred plane for the fourth atom.
    def distances(points):
        return np.linalg.norm(points[:, None] - points, axis=-1)

    np.testing.assert_allclose(distances(rebuilt), distances(xyz), atol=3e-7)


def test_signed_dihedral_angle_is_the_negated_iupac_dihedral():
    square = [
        np.array(p, dtype=float) for p in ([1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 1, 1])
    ]
    assert _signed_dihedral_angle(*square) == pytest.approx(np.pi / 2)
    assert _signed_dihedral_angle(*square[::-1]) == pytest.approx(np.pi / 2)
    assert _signed_dihedral_angle(*(p * [1, 1, -1] for p in square)) == pytest.approx(
        -np.pi / 2
    )


@pytest.mark.parametrize("target", ["ace", "pr", "trypsin"])
def test_internal_coordinates_recover_all_reference_bonds_and_angles(target):
    """Rebuilding an absent table must include ring closures and branched angles."""
    path = data_path("protein_ligand_test", f"{target}.xtal-lig.mmff94.tmol")
    prep = load_params_file(path)[0]
    rebuilt = _build_cartbonded_params(prep.residue_type)

    def targets(params):
        return {
            **{frozenset((p.atm1, p.atm2)): p.x0 for p in params.length_parameters},
            **{
                (p.atm2, frozenset((p.atm1, p.atm3))): p.x0
                for p in params.angle_parameters
            },
        }

    assert targets(rebuilt) == pytest.approx(targets(prep.cartbonded_params), abs=1e-5)
