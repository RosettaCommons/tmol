"""Prepared OptH must preserve fresh-coordinate packing and reject edits."""

import copy

import pytest
import torch

from tmol import (
    extended_pose_stack_from_sequences,
    pose_stack_from_file,
    beta2016_score_function,
    pack_rotamers,
    PackerTask,
    PackerPalette,
)
from tmol.pack.rotamer._samplers import OptHSampler
from tmol.pack import PreparedOptHTask


def test_prepared_opth_matches_fresh_tasks(ubq_pdb, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    score = beta2016_score_function(device=torch_device)
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    for displacement in (0.0, 0.01):
        live = copy.copy(pose)
        live.coords = pose.coords.clone()
        live.coords[:, :, 0] += displacement * torch.sin(
            torch.arange(live.coords.shape[1], device=torch_device)
        )
        sampler = OptHSampler(flip_NHQ=False)
        ordinary = PackerTask(live, PackerPalette())
        types = live.block_type_ind64
        mask = (types >= 0) & sampler.defines_rotamers_for_block_types(
            live.packed_block_types, types.clamp_min(0)
        )
        ordinary.restrict_to_repacking()
        ordinary.add_conformer_sampler_by_block_mask(sampler, mask)
        ordinary.disable_packing_by_block_mask((types >= 0) & ~mask)
        with torch.no_grad():
            expected = pack_rotamers(live, score, ordinary, seed=42)
            actual = pack_rotamers(live, score, prepared, seed=42)
        torch.testing.assert_close(
            actual.coords, expected.coords, rtol=0, atol=0, equal_nan=True
        )
        torch.testing.assert_close(
            live.coords,
            pose.coords
            + torch.stack(
                [
                    displacement
                    * torch.sin(
                        torch.arange(live.coords.shape[1], device=torch_device)
                    ),
                    torch.zeros(live.coords.shape[1], device=torch_device),
                    torch.zeros(live.coords.shape[1], device=torch_device),
                ],
                dim=-1,
            )[None],
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_prepared_opth_checks_topology_and_keeps_rng(ubq_pdb, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    rng = torch.random.get_rng_state().clone()
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    assert torch.equal(rng, torch.random.get_rng_state())
    changed = copy.copy(pose)
    changed.block_type_ind = pose.block_type_ind.clone()
    with pytest.raises(ValueError, match="topology changed"):
        prepared.bind(changed)
    pose.block_type_ind.add_(0)
    with pytest.raises(ValueError, match="topology changed"):
        prepared.bind(pose)


def test_prepared_opth_snapshot_reuses_annotations(ubq_pdb, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    score = beta2016_score_function(device=torch_device)
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    state = prepared.snapshot()
    restored = PreparedOptHTask(pose, flip_NHQ=False, state=state)
    with torch.no_grad():
        expected = pack_rotamers(pose, score, prepared, seed=42)
        actual = pack_rotamers(pose, score, restored, seed=42)
    torch.testing.assert_close(
        actual.coords, expected.coords, rtol=0, atol=0, equal_nan=True
    )
    with pytest.raises(ValueError, match="settings"):
        PreparedOptHTask(pose, flip_NHQ=True, state=state)
    with pytest.raises(ValueError, match="chemistry, topology or settings"):
        PreparedOptHTask(pose, flip_NHQ=False, state={"protocol": state["protocol"]})
    bad_attr = {
        **state,
        "annotations": (
            (state["annotations"][0][0], (("unexpected_attr", 1),)),
            *state["annotations"][1:],
        ),
    }
    with pytest.raises(ValueError, match="unsupported annotation attribute"):
        PreparedOptHTask(pose, flip_NHQ=False, state=bad_attr)
    with pytest.raises(ValueError, match="annotations are malformed"):
        PreparedOptHTask(pose, flip_NHQ=False, state={**state, "annotations": None})


@pytest.mark.parametrize("dense", (False, True))
def test_prepared_opth_rejects_bondsep_edits(torch_device, dense):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    if dense:
        pose.inter_block_bondsep = pose.inter_block_bondsep.to_dense()
    distances = pose.inter_block_bondsep if dense else pose.bondsep
    with torch.inference_mode():
        prepared = PreparedOptHTask(pose, flip_NHQ=False)
    prepared.bind(pose)
    restored = PreparedOptHTask(pose, state=prepared.snapshot(), flip_NHQ=False)
    distances.add_(0)
    with pytest.raises(ValueError, match="inter_block_bondsep"):
        restored.bind(pose)
    with pytest.raises(ValueError, match="inter_block_bondsep"):
        prepared.snapshot()


def test_prepared_opth_requires_versioned_topology(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device)
    with torch.inference_mode():
        frozen = pose.clone()
    with pytest.raises(ValueError, match="inference_mode"):
        PreparedOptHTask(frozen)


def test_prepared_opth_double_instantiation_remaps_residue_aliases(
    ubq_pdb, torch_device
):
    from tmol_core.pack.fingerprint import prepare_pbt_atom_copy_plan

    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    pbt = pose.packed_block_types
    first = PreparedOptHTask(pose, flip_NHQ=False)
    second = PreparedOptHTask(pose, flip_NHQ=False)
    assert id(second._sampler) != id(first._sampler)
    # Residue-level aliases must track the second sampler after fingerprint reuse.
    assert any(
        id(second._sampler) in getattr(rt, "_mc_sampler_aliases", {})
        for rt in pbt.active_block_types
    )
    assert all(
        id(first._sampler) not in getattr(rt, "_mc_sampler_aliases", {})
        for rt in pbt.active_block_types
    )
    restored = PreparedOptHTask(pose, flip_NHQ=False, state=second.snapshot())
    plan = prepare_pbt_atom_copy_plan(pbt)
    assert id(restored._sampler) in plan.sampler_mapping
