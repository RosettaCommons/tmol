import pytest

from ._cif_fixtures import _LIGANDS, _VARIANTS, _load_ligand_array


def _canonical(smiles: str) -> str | None:
    """Canonical, stereo-free SMILES for connectivity comparison."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol)


@pytest.mark.parametrize("stem", sorted(_LIGANDS))
@pytest.mark.parametrize("variant", _VARIANTS)
def test_cif_smiles_matches_reference(stem: str, variant: str) -> None:
    """SMILES derivation reproduces the reference for both CIF variants."""
    from tmol_core.ligand import ligand_smiles_from_atom_array

    code, expected = _LIGANDS[stem]
    arr = _load_ligand_array(stem, variant)
    smiles = ligand_smiles_from_atom_array(arr, res_name=code)
    assert _canonical(smiles) == _canonical(expected)


@pytest.mark.parametrize("stem", sorted(_LIGANDS))
def test_mapped_smiles_preserves_heavy_atom_source_order(stem: str) -> None:
    """Explicit input hydrogens do not suppress heavy-atom map numbers."""
    from tmol_core.ligand import ligand_smiles_from_atom_array
    from tmol_core.ligand._rdkit_backend import _source_atom_order_from_mapped_smiles

    code, _ = _LIGANDS[stem]
    arr = _load_ligand_array(stem, "bonds_present")
    smiles = ligand_smiles_from_atom_array(arr, res_name=code, with_atom_map=True)
    source_order = _source_atom_order_from_mapped_smiles(smiles)
    expected = tuple(i for i, element in enumerate(arr.element) if element != "H")
    assert source_order is not None
    assert sorted(source_order) == sorted(expected)


def test_smiles_hard_fail_without_bond_table() -> None:
    """A bondless input is a hard error: bond orders must come from the input.

    Bond perception from 3D geometry is intentionally disabled, so an AtomArray
    with no bond table (e.g. a plain PDB ligand) must raise rather than guess
    chemistry.
    """
    import biotite.structure as struc
    import numpy as np

    from tmol_core.ligand import ligand_smiles_from_atom_array

    arr = _load_ligand_array("vww", "bonds_absent")
    arr.bonds = struc.BondList(len(arr))
    arr.res_name = np.array(["LIG"] * len(arr), dtype=arr.res_name.dtype)
    assert arr.bonds.get_bond_count() == 0

    with pytest.raises(ValueError, match="no bond table"):
        ligand_smiles_from_atom_array(arr, res_name="LIG")
