"""SMILES preparation against Rosetta reference graphs, charges and CHI axes."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from rdkit import Chem

from tests.core.ligand import (
    compare_semantic,
    load_parity_manifest,
    parse_reference_params,
    reference_bond_keys,
)
from tests.scientific.io import assert_finite_score
from tmol_core.ligand._detect import _nonstandard_residue_info_from_mol2_block
from tmol_core.ligand._rdkit_backend import smiles_to_charged_mol2
from tmol_core.ligand._rdkit_mol import _ligand_atom_array_to_rdkit_mol
from tmol_core.ligand._registry import _inject_ligand_preparations

_SEED = load_parity_manifest()


@pytest.mark.usefixtures("conformer_execution")
@pytest.mark.parametrize(
    "smiles",
    [
        "CC(=O)[O-]",
        "c1ccc(-c2ccccc2)cc1",
        "O=P([O-])([O-])[O-]",
        "c1c[nH+]c[nH]1",
        "Nc1nc2c(ncn2C)c(=O)[nH]1",
        "O=S(=O)([O-])[O-]",
        "[Cl-]",
        "[I-]",
    ],
)
def test_mol2_roundtrip_preserves_delocalized_chemistry_and_scores(
    smiles, api, backend, device, default_database
):
    generated = smiles_to_charged_mol2(smiles, seed=20250828)
    info = _nonstandard_residue_info_from_mol2_block(generated.mol2, res_name="LGX")
    mol = _ligand_atom_array_to_rdkit_mol(info, keep_hydrogens=True)
    assert all(atom.IsInRing() for atom in mol.GetAtoms() if atom.GetIsAromatic())
    assert all(bond.IsInRing() for bond in mol.GetBonds() if bond.GetIsAromatic())
    Chem.SanitizeMol(mol)
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.MolToSmiles(
        Chem.MolFromSmiles(smiles)
    )
    prep = api.ligand.prepare_single_ligand(info)
    # The mol2 text quantizes every partial charge to four decimals, so the
    # achievable agreement scales with atom count. This still catches the
    # whole-unit errors a mistyped charge model produces.
    assert sum(prep.partial_charges.values()) == pytest.approx(
        Chem.GetFormalCharge(mol), abs=1e-4 * mol.GetNumAtoms()
    )
    db = _inject_ligand_preparations(default_database, [prep])
    pose = api.pose_stack_from_atom_array(
        info.atom_array, device=device, param_db=db, optimize_hydrogens=False
    )
    assert_finite_score(backend, pose, db)


def _prepare_reference(api, entry):
    # The reference already specifies the protonation state.
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        entry.expected_prot_smiles, res_name=entry.name, protonate=False
    )
    return api.ligand.prepare_single_ligand(info), parse_reference_params(entry.params)


def _semantic_match(prep, ref, *, skip_charges):
    """Use one heavy-atom mapping for the graph, charges and torsion axes."""
    atoms = [SimpleNamespace(name=n, atom_type=t) for n, t, _ in ref.atoms]
    bonds = [
        (*sorted(pair), label, ring) for pair, label, ring in reference_bond_keys(ref)
    ]
    view = SimpleNamespace(
        residue_type=SimpleNamespace(atoms=atoms, bonds=bonds),
        partial_charges=ref.charges,
        cartbonded_params=SimpleNamespace(
            length_parameters=(), angle_parameters=(), improper_parameters=()
        ),
    )
    # Rosetta references omit the geometry-derived CartBonded parameters.
    skip = {"cartbonded_params"}
    if skip_charges:
        skip.add("partial_charges")
    result = compare_semantic(
        prep, view, charge_tolerance=0.05, skip_checks=frozenset(skip)
    )
    mapping = result.heavy_atom_map
    if mapping is None:
        return False, result
    axes = set()
    for tor in prep.residue_type.torsions:
        b, c = tor.b.atom, tor.c.atom
        if b not in mapping or c not in mapping:
            return False, result
        axes.add(frozenset((mapping[b], mapping[c])))
    expected = {frozenset(quad[1:3]) for _, quad, _ in ref.chis}
    return result.is_equivalent and axes == expected, result


@pytest.fixture(params=_SEED, ids=lambda entry: entry.name)
def entry_prep(api, request):
    return _prepare_reference(api, request.param)


def test_smiles_prep_structural_equivalence(entry_prep):
    ok, result = _semantic_match(*entry_prep, skip_charges=True)
    assert ok, result.details
    assert result.details["cartbonded_params"] == "skipped"


def test_smiles_prep_charge_equivalence(entry_prep):
    ok, result = _semantic_match(*entry_prep, skip_charges=False)
    assert ok, result.details


def test_changed_heavy_graph_is_detected(api):
    """Removing a heavy-atom bond breaks structural equivalence."""
    prep, ref = _prepare_reference(api, _SEED[0])
    heavy_bonds = [
        b for b in ref.bond_types if not any(n.startswith("H") for n in b[0])
    ]
    assert heavy_bonds
    mutated = replace(ref, bond_types=frozenset(set(ref.bond_types) - {heavy_bonds[0]}))
    ok, _ = _semantic_match(prep, mutated, skip_charges=True)
    assert not ok


def test_changed_chi_axis_is_detected(api):
    """Altering a CHI axis breaks structural equivalence."""
    prep, ref = _prepare_reference(api, _SEED[0])
    assert ref.chis, "ref1 must carry CHI records for this negative"
    chis = list(ref.chis)
    num, _quad, biaryl = chis[0]
    chis[0] = (num, ("ZZ0", "ZZ1", "ZZ2", "ZZ3"), biaryl)
    mutated = replace(ref, chis=tuple(chis))
    ok, _ = _semantic_match(prep, mutated, skip_charges=True)
    assert not ok  # the mutated CHI axis no longer matches the emitted set
