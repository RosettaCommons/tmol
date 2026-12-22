"""Conformer refinement, charge models and concurrent generation."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest
from rdkit import Chem

from tests.data import DATA
from tmol_core.ligand import _rdkit_backend as rdkit

pytestmark = pytest.mark.usefixtures("conformer_execution")

SMILES = ("CC(=O)C", "CCC=O", "Oc1ccccc1", "[NH3+]CC(=O)[O-]", "OB(O)c1ccccc1")


def test_concurrent_generation_matches_serial(conformer_execution):
    generate = partial(
        rdkit.smiles_to_charged_mol2, seed=3, conformer_execution=conformer_execution
    )
    rdkit._seeded_coordinates.cache_clear()
    serial = [generate(s) for s in SMILES]
    rdkit._seeded_coordinates.cache_clear()
    with ThreadPoolExecutor(max_workers=len(SMILES)) as executor:
        assert list(executor.map(generate, SMILES)) == serial


@pytest.mark.parametrize(
    "smiles, charge_type",
    [
        ("CC(=O)[O-]", "MMFF94_CHARGES"),
        ("OB(O)c1ccccc1", "USER_CHARGES"),
        ("OP(O)(O)(O)O", "USER_CHARGES"),
        ("C[SH+](C)=O", "USER_CHARGES"),
    ],
    ids=["mmff94", "boron-eem", "phosphorane-eem", "sulfonium-eem"],
)
def test_generated_charge_model(smiles, charge_type) -> None:

    mol = rdkit._conformer(smiles, seed=0)
    chosen, charges = rdkit._partial_charges(mol, smiles)
    assert chosen == charge_type
    assert sum(charges) == pytest.approx(Chem.GetFormalCharge(mol), abs=1e-3)


def test_an_atom_no_force_field_types_keeps_its_built_geometry() -> None:
    """The octahedral S of SF5 has no MMFF94 or UFF type."""

    mol = rdkit._conformer("FS(F)(F)(F)(F)c1ccccc1", seed=0)
    xyz = mol.GetConformer().GetPositions()
    sulfur = mol.GetAtomWithIdx(1)
    bonds = [xyz[n.GetIdx()] - xyz[1] for n in sulfur.GetNeighbors()]
    units = [b / np.linalg.norm(b) for b in bonds]
    angles = [
        np.degrees(np.arccos(np.clip(np.dot(u, v), -1, 1)))
        for k, u in enumerate(units)
        for v in units[k + 1 :]
    ]
    assert all(1.5 < np.linalg.norm(b) < 2.0 for b in bonds)
    assert sorted(round(a / 90) for a in angles) == [1] * 12 + [2] * 3


def test_prepare_single_ligand_requires_protonation_and_charges(api) -> None:
    from tmol_core.ligand._preparation import _ligand_info_from_cif

    cif = DATA / "ligand_cif_fixtures" / "vww.bonds_present.cif"
    info = _ligand_info_from_cif(
        str(cif), None, atom_array_reader=api.atom_array_from_file
    )
    # Raw CIF info has no explicit-H / authoritative charges -> rejected.
    with pytest.raises(ValueError, match="requires a ligand that already"):
        api.ligand.prepare_single_ligand(info)


def test_a_generated_mol2_keeps_every_generated_atom(api):
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "C[SH+](C)=O", protonate=False, seed=0
    )
    assert len(info.atom_array) == 11
