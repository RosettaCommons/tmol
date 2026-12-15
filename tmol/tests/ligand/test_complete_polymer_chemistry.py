"""Preparation accepts complete free termini and partially observed phosphates."""

import biotite.structure.info as info
import numpy as np
import pytest

from tmol import ParameterDatabase
from tmol_core.ligand._polymer_profile import (
    _cap_residue,
    _complete_backbone_from_reference,
    _na_profile,
    _profile_for_atom_array,
)
from tmol.ligand import ligand_smiles_from_atom_array


@pytest.mark.parametrize("code", ["BAL", "ASP"])
def test_capping_replaces_terminal_hydroxyl_and_preserves_sidechain(code):
    array = info.residue(code)
    db = ParameterDatabase.get_default()
    profile = _profile_for_atom_array(array, {"N", "C"}, db.chemical)
    capped, _ = _cap_residue(array, profile)
    assert "OXT" not in capped.atom_name
    if code == "ASP":
        assert {"OD1", "OD2"} <= set(capped.atom_name)
    carbon = int(np.where(capped.atom_name == "C")[0][0])
    bonds = capped.bonds.as_array()
    assert sum(int(o) for i, j, o in bonds if carbon in (i, j)) == 4
    assert ligand_smiles_from_atom_array(capped, res_name=code)
    assert "OXT" in array.atom_name  # Source was not modified.


@pytest.mark.parametrize("missing", ["OP1", "OP2"])
def test_phosphate_completion_preserves_one_double_bond(missing):
    db = ParameterDatabase.get_default()
    profile = _na_profile(db.chemical, "dna")
    array = info.residue("8OG")
    array = array[~np.isin(array.atom_name, ["OP3", missing])]
    # Either localized resonance form is valid; the observed oxygen is double.
    bonds = array.bonds.as_array()
    for edge in bonds:
        names = {str(array.atom_name[i]) for i in edge[:2]}
        if "P" in names and names & {"OP1", "OP2"}:
            edge[2] = 2
    from biotite.structure import BondList

    array.bonds = BondList(len(array), bonds)
    completed = _complete_backbone_from_reference(array, profile, db)
    phosphorus = int(np.where(completed.atom_name == "P")[0][0])
    orders = [int(o) for i, j, o in completed.bonds.as_array() if phosphorus in (i, j)]
    assert sorted(orders) == [1, 1, 2]
    capped, _ = _cap_residue(completed, profile)
    assert ligand_smiles_from_atom_array(capped, res_name="8OG")


@pytest.mark.parametrize("replaced", ["OP1", "OP2"])
def test_phosphorothioate_does_not_receive_a_fifth_substituent(replaced):
    db = ParameterDatabase.get_default()
    array = info.residue("8OG")
    array = array[~np.isin(array.atom_name, ["OP3", "HOP3", "HO3'"])]
    sulfur = array.atom_name == replaced
    array.atom_name[sulfur] = "SP"
    array.element[sulfur] = "S"
    profile = _profile_for_atom_array(array, {"P", "O3'"}, db.chemical)
    assert profile.down == ("down", "P")
    completed = _complete_backbone_from_reference(array, profile, db)
    assert replaced not in completed.atom_name
    capped, _ = _cap_residue(completed, profile)
    p = int(np.flatnonzero(capped.atom_name == "P")[0])
    neighbors, _ = capped.bonds.get_bonds(p)
    assert sorted(capped.element[neighbors]) == ["O", "O", "O", "S"]


def test_patch_cannot_reassign_a_source_phosphate_oxygen():
    import attr
    from tmol_core.chemical import AtomAlias

    chem = ParameterDatabase.get_default().chemical
    base = next(r for r in chem.residues if r.name == "RA")
    modified = attr.evolve(
        base,
        name="X_RA",
        atom_aliases=(*base.atom_aliases, AtomAlias(name="OP2", alt_name="OP3")),
    )
    patched = chem.with_added_residues([modified])
    variants = [r for r in patched.residues if r.name.startswith("X_RA")]
    assert any("na3prime" in rt.name for rt in variants)
    assert all("OP3" not in {a.name for a in rt.atoms} for rt in variants)
    assert any(r.name == "RA:na5primephos" for r in patched.residues)
