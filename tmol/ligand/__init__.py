"""Ligand typing, preparation, fragmentation, and serialization."""

from tmol_core.ligand import (
    _detect as _core_detect,
    _params_io as _core_params_io,
    _preparation as _core_preparation,
)
from tmol_core.ligand._block_type_smiles import (  # noqa: F401
    smiles_from_block_type,
    smiles_from_pose_stack,
)
from tmol_core.ligand._detect import (
    NonStandardResidueInfo,
    nonstandard_residue_info_from_mol2,
)
from ._execution import _with_torch_execution
from ._fragmentation import FRAGMENT_ID_ANNOTATION  # noqa: F401
from tmol_core.ligand._params_file import (  # noqa: F401
    TMOL_FORMAT_VERSION,
    inject_params_file,
    inject_params_files,
    load_params_file,
)
from tmol_core.ligand._params_io import write_params_file
from tmol_core.ligand._preparation import LigandPreparationError, prepare_single_ligand
from tmol_core.ligand._structure_to_smiles import (
    ligand_smiles_from_atom_array,
)  # noqa: F401

nonstandard_residue_info_from_smiles_via_mol2 = _with_torch_execution(
    _core_detect.nonstandard_residue_info_from_smiles_via_mol2
)
write_params_from_mol2 = _with_torch_execution(_core_params_io.write_params_from_mol2)
prepare_ligand_from_cif = _with_torch_execution(
    _core_preparation.prepare_ligand_from_cif
)
prepare_ligand_from_mol2 = _with_torch_execution(
    _core_preparation.prepare_ligand_from_mol2
)
prepare_ligand_from_smiles = _with_torch_execution(
    _core_preparation.prepare_ligand_from_smiles
)
prepare_ligands = _with_torch_execution(_core_preparation.prepare_ligands)
_prepare_ligands_from_smiles = _with_torch_execution(
    _core_preparation._prepare_ligands_from_smiles
)

__all__ = [
    "FRAGMENT_ID_ANNOTATION",
    "LigandPreparationError",
    "NonStandardResidueInfo",
    "TMOL_FORMAT_VERSION",
    "inject_params_file",
    "inject_params_files",
    "ligand_smiles_from_atom_array",
    "load_params_file",
    "nonstandard_residue_info_from_mol2",
    "nonstandard_residue_info_from_smiles_via_mol2",
    "prepare_ligand_from_cif",
    "prepare_ligand_from_mol2",
    "prepare_ligand_from_smiles",
    "prepare_ligands",
    "prepare_single_ligand",
    "smiles_from_block_type",
    "smiles_from_pose_stack",
    "write_params_file",
    "write_params_from_mol2",
]
