"""PyTorch bindings for the shared restraint builders."""

from tmol_core.pose.pose_stack import PoseStack
from tmol.score._standard_terms import ConstraintEnergyTerm

constrain_all_ca = ConstraintEnergyTerm.constrain_all_ca
constrain_closest_interchain_ca_pair = (
    ConstraintEnergyTerm.constrain_closest_interchain_ca_pair
)


def create_mainchain_coordinate_constraints(pose_stack: PoseStack) -> PoseStack:
    """Add coordinate constraints for every declared polymer main-chain atom."""
    return ConstraintEnergyTerm._add_coordinate_constraints(pose_stack)
