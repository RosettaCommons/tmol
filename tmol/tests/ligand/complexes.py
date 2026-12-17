"""Torch inputs shared by docking and grid scoring."""

import torch

from tests.scientific.ligand.interface import LIGAND_RES_NAME, load_complex
from tmol_core.backend import get_backend


def load_target_pose(target="cdk2", *, device=None, dtype=None):
    """Use double precision on CPU and single precision on CUDA by default."""
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.float64 if device.type == "cpu" else torch.float32
    pose, database = load_complex(get_backend("torch"), target, device)
    pose.coords = pose.coords.to(dtype=dtype)
    return pose, database


def find_ligand_block(pose):
    types = pose.packed_block_types.active_block_types
    blocks = [
        b
        for b, t in enumerate(pose.block_type_ind64[0].tolist())
        if t >= 0 and types[t].name3 == LIGAND_RES_NAME
    ]
    assert len(blocks) == 1
    return blocks[0]


def ligand_coordinates(pose_stack, ligand: int) -> torch.Tensor:
    offset = int(pose_stack.block_coord_offset64[0, ligand])
    n_atoms = pose_stack.block_type(0, ligand).n_atoms
    return pose_stack.coords[:, offset : offset + n_atoms]


def ligand_scoring_inputs(pose_stack):
    pbt = pose_stack.packed_block_types
    coords = []
    atom_type_names = []
    charges = []
    for block_index, block_type_index_tensor in enumerate(pose_stack.block_type_ind[0]):
        block_type_index = int(block_type_index_tensor)
        if block_type_index < 0:
            continue
        block_type = pbt.active_block_types[block_type_index]
        if block_type.name3 != LIGAND_RES_NAME:
            continue
        n_atoms = int(pbt.n_atoms[block_type_index])
        offset = int(pose_stack.block_coord_offset64[0, block_index])
        coords.append(pose_stack.coords[0, offset : offset + n_atoms])
        atom_type_names.extend(atom.atom_type for atom in block_type.atoms[:n_atoms])
        charges.append(pbt.elec_partial_charge[block_type_index, :n_atoms])
    return (
        torch.cat(coords).to(dtype=torch.float64).contiguous(),
        tuple(atom_type_names),
        torch.cat(charges).to(dtype=torch.float64).contiguous(),
    )
