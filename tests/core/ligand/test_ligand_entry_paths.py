"""MOL2 and parameter file parsing without frontend dependencies."""

import pytest
from tests.data import COMT_MOL2


def test_nonstandard_residue_info_from_mol2_block_roundtrips() -> None:
    from tmol_core.ligand import nonstandard_residue_info_from_mol2
    from tmol_core.ligand._detect import _nonstandard_residue_info_from_mol2_block

    mol2_path = COMT_MOL2
    from_file = nonstandard_residue_info_from_mol2(mol2_path, res_name="LG1")
    from_block = _nonstandard_residue_info_from_mol2_block(
        mol2_path.read_text(), res_name="LG1"
    )
    assert from_file.atom_names == from_block.atom_names
    assert from_file.elements == from_block.elements


@pytest.mark.parametrize(
    "content, match",
    [
        ("- a\n- b\n", "Expected mapping"),
        ("chemical: {}\n", "no 'version' field"),
        ('version: "99.0"\nchemical: {}\n', "incompatible"),
        ('version: "1.0"\nresidues: []\n', "deprecated flat schema"),
    ],
)
def test_tmol_loader_rejects_bad_files(tmp_path, content, match) -> None:
    from tmol_core.ligand import load_params_file

    bad = tmp_path / "bad.tmol"
    bad.write_text(content)
    with pytest.raises(ValueError, match=match):
        load_params_file(bad)


@pytest.mark.parametrize("charge", [0, -1])
def test_mol2_oxyacid_type_preserves_declared_charge(charge):
    from rdkit import Chem
    from tmol_core.ligand._detect import _apply_mol2_metadata

    text = (
        "@<TRIPOS>MOLECULE\noxygen\n2 1 0\nSMALL\nNO_CHARGES\n"
        "@<TRIPOS>ATOM\n1 P 0 0 0 P.3\n2 O 1.5 0 0 O.co2\n"
        "@<TRIPOS>BOND\n1 1 2 1\n"
        f"@<TRIPOS>UNITY_ATOM_ATTR\n2 1\ncharge {charge}\n"
    )
    molecule = Chem.MolFromMol2Block(text, sanitize=False, removeHs=False)
    declared, synthesized = _apply_mol2_metadata(molecule, text)
    assert declared == {1: charge}
    assert 1 not in synthesized
    assert molecule.GetAtomWithIdx(1).GetFormalCharge() == charge
