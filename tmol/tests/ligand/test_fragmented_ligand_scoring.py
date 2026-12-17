"""Torch packing and masked minimization of annotated ligand fragments."""

import torch

from tests.scientific.ligand.fragments import build_fragmented


def _fragment_block_mask(pose, mapping):
    mask = torch.zeros_like(pose.block_type_ind, dtype=torch.bool)
    for entry in mapping.entries:
        mask[entry.pose_ind, entry.block_ind] = True
    return mask


def test_fragmented_ligand_minimize_and_pack_e2e(torch_device):
    from tmol import run_cart_min
    from tmol.ops import (
        build_coord_mask_for_mask_and_interacting_atoms,
        calculate_block_pair_ddg,
    )
    from tmol import beta2016_score_function, calculate_fragment_interactions

    pose, context, mapping = build_fragmented(torch_device)
    fragment_mask = _fragment_block_mask(pose, mapping)
    sfxn = beta2016_score_function(
        device=torch_device, param_db=context.parameter_database
    )

    wpsm = sfxn.render_whole_pose_scoring_module(pose)
    start_score = wpsm(pose.coords)
    coord_mask = build_coord_mask_for_mask_and_interacting_atoms(pose, fragment_mask)
    minimized = run_cart_min(
        pose.clone(), sfxn, coord_mask, optimizer_kwargs={"max_iter": 1}
    )
    end_score = wpsm(minimized.coords)
    assert torch.all(end_score < start_score)

    fragment_partner = ~fragment_mask & (pose.block_type_ind >= 0)
    packed_ddg, packed = calculate_block_pair_ddg(
        pose.clone(),
        fragment_mask,
        fragment_partner,
        sfxn=sfxn,
        sum_terms=True,
        minimize=False,
        pack=True,
        return_pose_stack=True,
    )
    assert torch.isfinite(packed_ddg).all()
    assert packed.split_block_mapping is not None

    packed_fragment_mask = _fragment_block_mask(packed, mapping)
    packed_partner = ~packed_fragment_mask & (packed.block_type_ind >= 0)
    attributed = calculate_fragment_interactions(
        packed,
        packed_partner,
        sfxn=sfxn,
        sum_terms=True,
    )
    torch.testing.assert_close(
        attributed.scores.sum(dim=1), packed_ddg, rtol=1e-5, atol=1e-5
    )
