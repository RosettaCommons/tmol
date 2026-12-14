import attrs
import torch

from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.constraints import (
    closest_interchain_ca_pairs,
    mainchain_atom_indices,
)


def _append_constraints(
    pose_stack: PoseStack, fn, atoms: torch.Tensor, params: torch.Tensor
) -> PoseStack:
    from tmol.pose._constraint_set import ConstraintSet

    cs = pose_stack.constraint_set or ConstraintSet.create_empty(
        n_poses=pose_stack.n_poses, device=pose_stack.device
    )
    return attrs.evolve(
        pose_stack, constraint_set=cs.add_constraints(fn, atoms, params)
    )


def constrain_closest_interchain_ca_pair(
    pose_stack: PoseStack, chain_a: str, chain_b: str, *, std_dev: float = 0.5
) -> PoseStack:
    """Restrain the closest CA-CA pair between two chains to its current distance."""
    from tmol.ops import get_chain_mask
    from tmol.score._standard_terms import ConstraintEnergyTerm

    atoms_np, params_np = closest_interchain_ca_pairs(
        pose_stack.packed_block_types.active_block_types,
        pose_stack.block_type_ind64.cpu().numpy(),
        pose_stack.block_coord_offset64.cpu().numpy(),
        pose_stack.coords.detach().cpu().numpy(),
        get_chain_mask(pose_stack, chain_a).cpu().numpy(),
        get_chain_mask(pose_stack, chain_b).cpu().numpy(),
        chain_a,
        chain_b,
        std_dev=std_dev,
    )
    dev = pose_stack.device
    return _append_constraints(
        pose_stack,
        ConstraintEnergyTerm.harmonic,
        torch.as_tensor(atoms_np, dtype=torch.int32, device=dev),
        torch.as_tensor(params_np, dtype=torch.float32, device=dev),
    )


def _add_coordinate_constraints(
    pose_stack: PoseStack, atom_names=None, *, std_dev: float = 0.5
) -> PoseStack:
    from tmol.score._standard_terms import ConstraintEnergyTerm

    pose_inds, block_inds, local_atoms, flat_atoms = mainchain_atom_indices(
        pose_stack.packed_block_types.active_block_types,
        pose_stack.block_type_ind64.cpu().numpy(),
        pose_stack.block_coord_offset64.cpu().numpy(),
        atom_names=atom_names,
    )
    dev = pose_stack.device
    pose_t, block_t, local_t, flat_t = (
        torch.as_tensor(a, dtype=torch.int64, device=dev)
        for a in (pose_inds, block_inds, local_atoms, flat_atoms)
    )
    atoms = torch.stack((pose_t, block_t, local_t), dim=-1).to(torch.int32).unsqueeze(1)
    params = torch.zeros((len(pose_inds), 5), dtype=torch.float32, device=dev)
    if len(pose_inds):
        params[:, 1:4] = pose_stack.coords[pose_t, flat_t]
    params[:, 4] = std_dev
    return _append_constraints(
        pose_stack, ConstraintEnergyTerm.harmonic_coordinate, atoms, params
    )


def constrain_all_ca(pose_stack: PoseStack) -> PoseStack:
    """Add coordinate constraints at every available protein CA atom."""
    return _add_coordinate_constraints(pose_stack, atom_names=("CA",))


def create_mainchain_coordinate_constraints(pose_stack: PoseStack) -> PoseStack:
    """Add coordinate constraints for every declared polymer main-chain atom."""
    return _add_coordinate_constraints(pose_stack)
