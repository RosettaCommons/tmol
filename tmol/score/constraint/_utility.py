"""PyTorch bindings for the shared restraint builders."""

from types import SimpleNamespace

from tmol.score._standard_terms import ConstraintEnergyTerm
from tmol_core.pose.pose_stack import PoseStack

constrain_all_ca = ConstraintEnergyTerm.constrain_all_ca
constrain_closest_interchain_ca_pair = (
    ConstraintEnergyTerm.constrain_closest_interchain_ca_pair
)

_EMPTY_MAINCHAIN_PROPS = SimpleNamespace(polymer=SimpleNamespace(mainchain_atoms=()))


def _safe_mainchain_block_types(active_block_types):
    wrapped = []
    changed = False
    for bt in active_block_types:
        if bt.properties.polymer.mainchain_atoms is None:
            wrapped.append(
                SimpleNamespace(
                    properties=_EMPTY_MAINCHAIN_PROPS,
                    atom_to_idx=bt.atom_to_idx,
                )
            )
            changed = True
        else:
            wrapped.append(bt)
    return wrapped if changed else None


def create_mainchain_coordinate_constraints(pose_stack: PoseStack) -> PoseStack:
    """Add coordinate constraints for every declared polymer main-chain atom."""
    safe = _safe_mainchain_block_types(pose_stack.packed_block_types.active_block_types)
    if safe is None:
        return ConstraintEnergyTerm._add_coordinate_constraints(pose_stack)
    proxy = SimpleNamespace(
        packed_block_types=SimpleNamespace(active_block_types=safe),
        block_type_ind=pose_stack.block_type_ind,
        block_coord_offset=pose_stack.block_coord_offset,
        coords=pose_stack.coords,
        device=pose_stack.device,
        n_poses=pose_stack.n_poses,
        constraint_set=pose_stack.constraint_set,
        replace=pose_stack.replace,
    )
    return ConstraintEnergyTerm._add_coordinate_constraints(proxy)
