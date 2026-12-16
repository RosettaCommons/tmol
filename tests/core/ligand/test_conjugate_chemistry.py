"""Independent host checks for caps and attachment parameters."""

import math

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from tmol_core.ligand._conjugate_model import _without_cross_bonds_to
from tmol_core.ligand._connection_params import MMFF_HARMONIC_CONVERSION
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
