"""Live hydrogen construction must agree with the ordinary pose builder."""

import pytest
import torch

from tmol import pose_stack_from_file
from tmol.io.details._build_missing_leaf_atoms import _build_missing_leaf_atoms
from tmol.io.details._tensor_leaf_atoms import _TensorLeafPlan


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_tensor_leaf_placement(request, fixture, torch_device):
    pose = pose_stack_from_file(
        request.getfixturevalue(fixture),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pbt = pose.packed_block_types
    types = pose.block_type_ind64
    atom = torch.arange(pbt.max_n_atoms, device=pose.device)
    real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types][..., None])
    missing = pbt.atom_is_hydrogen[types].bool() & real
    if fixture == "rna_pdb":
        # Exercise a terminal oxygen whose bonded neighbors fix its frame.
        residue = pbt.active_block_types[int(types[0, 1])]
        missing[0, 1, residue.atom_to_idx["OP1"]] = True
    source = torch.where(~missing[real])[0].flip(0)
    plan = _TensorLeafPlan.from_pose(pose, source)
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source]
        heavy = heavy + displacement * torch.sin(heavy)
        packed = torch.full_like(pose.coords, float("nan"))
        packed[0, source] = heavy
        block = packed.new_zeros((*real.shape, 3))
        block[real] = packed[pose.real_atoms]
        expected = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        actual = plan(heavy)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[0, source], heavy, rtol=0, atol=0)
    with pytest.raises(ValueError, match="mapping"):
        _TensorLeafPlan.from_pose(pose, source.repeat(2))
    with pytest.raises(ValueError, match="layout"):
        plan(heavy[:-1])
