"""Independent host checks for caps and attachment parameters."""

import math

import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.ligand._conjugate_model import _without_cross_bonds_to
from tmol_core.ligand._connection_params import MMFF_HARMONIC_CONVERSION
from tmol_core.ligand._preparation import _bond_lengths_by_site
from ._components import serine_bonded_to_boronate


def test_cutting_an_unprepared_partner_keeps_its_own_bonds():
    """Only the bond across residues goes; the ligand's own chemistry is intact."""
    array = serine_bonded_to_boronate()
    trimmed = _without_cross_bonds_to(array, {"BXX"})

    def pairs(structure):
        return {frozenset(bond[:2]) for bond in structure.bonds.as_array().tolist()}

    og = int(np.flatnonzero(array.atom_name == "OG")[0])
    boron = int(np.flatnonzero(array.element == "B")[0])
    assert pairs(array) - pairs(trimmed) == {frozenset((og, boron))}
    assert len(array) == len(trimmed)


def _only_mmff_term(mol, term):
    props = AllChem.MMFFGetMoleculeProperties(mol)
    assert props is not None
    for name in ("Bond", "Angle", "StretchBend", "Oop", "Torsion", "VdW", "Ele"):
        getattr(props, f"SetMMFF{name}Term")(name == term)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    force_field = AllChem.MMFFGetMoleculeForceField(mol, props)
    assert force_field is not None
    return props, force_field


@pytest.mark.parametrize(
    "smiles,term", [("O", "Bond"), ("O", "Angle"), ("C#N", "Angle")]
)
def test_harmonic_units_against_rdkit_energy_and_force_curvature(smiles, term):
    # Water gives one angle and two bonds. Moving one H radially changes just
    # one enabled bond; moving it on a unit circle changes just the angle.
    # HCN additionally exercises MMFF's special linear-angle expression.
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    props, force_field = _only_mmff_term(mol, term)
    if term == "Bond":
        _, constant, target = props.GetMMFFBondStretchParams(mol, 0, 1)
    else:
        _, constant, target = props.GetMMFFAngleBendParams(mol, 1, 0, 2)
        target = math.radians(target)

    def sample(delta):
        value = target + delta
        if term == "Bond":
            xyz = np.array([[0.0, 0.0, 0.0], [value, 0.0, 0.0], [0.0, 1.0, 0.0]])
            direction = np.array([1.0, 0.0, 0.0])
        else:
            xyz = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [math.cos(value), math.sin(value), 0.0],
                    [1.0, 0.0, 0.0],
                ]
            )
            direction = np.array([-math.sin(value), math.cos(value), 0.0])
        energy = force_field.CalcEnergy(xyz.ravel().tolist())
        gradient = np.array(force_field.CalcGrad(xyz.ravel().tolist())).reshape(-1, 3)
        return energy, gradient[1].dot(direction)

    step = 1e-4
    lower, center, upper = [sample(x) for x in (-step, 0.0, step)]
    expected = MMFF_HARMONIC_CONVERSION * constant
    assert center[1] == pytest.approx(0.0, abs=1e-9)
    assert (upper[0] - 2 * center[0] + lower[0]) / step**2 == pytest.approx(
        expected, rel=3e-7
    )
    assert (upper[1] - lower[1]) / (2 * step) == pytest.approx(expected, rel=3e-7)


def test_attachment_measurements_distinguish_insertion_codes():
    array = struc.AtomArray(4)
    array.chain_id[:] = "A"
    array.res_id[:] = 1
    array.ins_code[:] = ["", "", "A", "A"]
    array.res_name[:] = "LIG"
    array.atom_name[:] = ["C1", "O1", "C1", "O1"]
    array.coord[:] = [[0, 0, 0], [0, 1, 0], [1.4, 1, 0], [1.4, 2, 0]]
    array.bonds = struc.BondList(4, np.array([[0, 1, 1], [1, 2, 1], [2, 3, 1]]))
    lengths = _bond_lengths_by_site(array)
    assert lengths == {
        ("LIG", "C1"): pytest.approx(1.4),
        ("LIG", "O1"): pytest.approx(1.4),
    }


@pytest.mark.parametrize("invalid", [np.nan, np.inf, 0.0])
def test_unresolved_repeat_does_not_overwrite_measured_attachment(invalid):
    array = struc.AtomArray(4)
    array.res_id[:] = [1, 2, 3, 4]
    array.res_name[:] = ["A", "B", "A", "B"]
    array.atom_name[:] = ["O", "C", "O", "C"]
    array.coord[:] = [[0, 0, 0], [1.4, 0, 0], [0, 0, 0], [invalid, 0, 0]]
    array.bonds = struc.BondList(4, np.array([[0, 1, 1], [2, 3, 1]]))
    for indices in ([0, 1, 2, 3], [2, 3, 0, 1]):
        measured = _bond_lengths_by_site(array[indices])
        assert measured == {
            ("A", "O"): pytest.approx(1.4),
            ("B", "C"): pytest.approx(1.4),
        }
