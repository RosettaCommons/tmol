"""Ligand CIFs with and without explicit bond tables."""

from tests.data import data_path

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
