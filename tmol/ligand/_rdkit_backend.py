"""Torch compatibility API over shared RDKit ligand preparation."""

from tmol_core.ligand import _rdkit_backend as _core
from ._execution import _with_torch_execution


def __getattr__(name):
    return getattr(_core, name)


_conformer = _with_torch_execution(_core._conformer)
_generate_coordinates = _with_torch_execution(_core._generate_coordinates)
_seeded_coordinates = _with_torch_execution(_core._seeded_coordinates)
smiles_to_charged_mol2 = _with_torch_execution(_core.smiles_to_charged_mol2)
