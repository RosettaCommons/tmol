from tests.data import data_path
import pytest

FIXTURE_DIR = data_path("ligand_cif_fixtures")

# stem -> (CCD residue code, reference canonical SMILES from the PLINDER SDF)
#   note (fd) this contains COO- fix
_LIGANDS: dict[str, tuple[str, str]] = {
    "vww": (
        "VWW",
        "N[C@@H](CCC(=O)N[C@@H](CSCc1ccccc1)C(=O)N[C@@H](C(=O)[O-])c1ccccc1)"
        "C(=O)[O-]",
    ),
    "sah": (
        "SAH",
        "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O",
    ),
}

_VARIANTS = ("bonds_present", "bonds_absent")


def _load_ligand_array(stem: str, variant: str):
    """Load a fixture ligand CIF into a single biotite ``AtomArray``."""
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(FIXTURE_DIR / f"{stem}.{variant}.cif")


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
