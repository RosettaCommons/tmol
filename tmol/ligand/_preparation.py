"""Torch compatibility proxy over shared ligand preparation."""

from tmol_core._compat import install_frontend_proxy
from tmol_core.ligand import _preparation as _core
from ._execution import _with_torch_execution

install_frontend_proxy(
    __name__,
    _core,
    decorator=_with_torch_execution,
    wrapped=(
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
