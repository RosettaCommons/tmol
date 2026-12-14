"""Torch compatibility API over shared ligand preparation."""

from tmol_core.ligand import _preparation as _core
from ._execution import _install_core_proxy

_install_core_proxy(
    __name__,
    _core,
    (
        "_prepare_polymer_residue",
        "_prepare_ligand_via_smiles",
        "_state_variants",
        "prepare_ligands",
        "_ligand_info_from_cif",
        "_inject_single",
        "prepare_ligand_from_cif",
        "prepare_ligand_from_smiles",
        "_prepare_ligands_from_smiles",
        "_prepare_mol2",
        "prepare_ligand_from_mol2",
    ),
)
