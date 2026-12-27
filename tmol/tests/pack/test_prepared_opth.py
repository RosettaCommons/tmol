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


@pytest.mark.parametrize("with_chain_id", (True, False))
def test_prepared_opth_allows_replace_evolve_and_chained_pack(
    ubq_pdb, torch_device, with_chain_id
):
    import attr

    pose = pose_stack_from_file(
        ubq_pdb, residue_end=15, device=torch_device, optimize_hydrogens=False
    )
    if not with_chain_id:
        pose = pose.replace(chain_id=None)
    score = beta2016_score_function(device=torch_device)
    prepared = PreparedOptHTask(pose, flip_NHQ=False)

    # PoseStack.replace, attr.evolve, and chained pack_rotamers reset lazy
    # *_64 / derived chain_id caches while preserving canonical topology.
    shifted = pose.coords + 0.01
    for updated in (
        pose.replace(coords=shifted),
        attr.evolve(pose, coords=shifted),
    ):
        with torch.no_grad():
            packed = pack_rotamers(updated, score, prepared, seed=7)
            repacked = pack_rotamers(packed, score, prepared, seed=7)
        assert torch.isfinite(repacked.coords).all()

    # Snapshot round-trip works with or without an explicit chain_id tensor.
    restored = PreparedOptHTask(pose, flip_NHQ=False, state=prepared.snapshot())
    restored.bind(pose.replace(coords=shifted))

    # Mutating or replacing chain_id must still be rejected.
    if with_chain_id:
        with pytest.raises(ValueError, match="chain_id"):
            prepared.bind(pose.replace(chain_id=None))
        with pytest.raises(ValueError, match="chain_id"):
            prepared.bind(pose.replace(chain_id=pose.chain_id.clone()))
        pose.chain_id.add_(0)
        with pytest.raises(ValueError, match="chain_id"):
            prepared.bind(pose)
    else:
        with pytest.raises(ValueError, match="chain_id"):
            prepared.bind(pose.replace(chain_id=pose.chain_id.clone()))
        with pytest.raises(ValueError, match="chain_id"):
            PreparedOptHTask(
                pose.replace(chain_id=pose.chain_id.clone()),
                flip_NHQ=False,
                state=prepared.snapshot(),
            )


@pytest.mark.parametrize(
    ("field", "with_chain_id", "dense"),
    [
        ("block_type_ind64", True, False),
        ("block_coord_offset64", True, False),
        ("inter_residue_connections64", True, False),
        ("chain_id64", True, False),
        ("chain_id", False, False),
        ("chain_id64", False, False),
        ("bondsep", True, True),
    ],
)
def test_prepared_opth_rejects_mutated_derived_caches(
    torch_device, field, with_chain_id, dense
):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    if not with_chain_id:
        pose = pose.replace(chain_id=None)
    if dense:
        pose.inter_block_bondsep = pose.inter_block_bondsep.to_dense()
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    derived = getattr(pose, field)
    derived.fill_(99)
    match = "inter_block_bondsep" if field == "bondsep" else field
    with pytest.raises(ValueError, match=match):
        prepared.bind(pose)


def test_prepared_opth_snapshot_is_isolated_from_post_snapshot_mutations(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    state = prepared.snapshot()
    assert state["topology"]["block_type_ind"] is not pose.block_type_ind
    assert (
        state["topology"]["inter_residue_connections"]
        is not pose.inter_residue_connections
    )
    assert state["bondsep"].bondsep is not pose.inter_block_bondsep.bondsep

    mutated_conn = pose.clone()
    mutated_conn.inter_residue_connections[0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="inter_residue_connections"):
        PreparedOptHTask(mutated_conn, flip_NHQ=False, state=state)

    pose.inter_residue_connections[0, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="inter_residue_connections"):
        PreparedOptHTask(pose, flip_NHQ=False, state=state)

    pose2 = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    state2 = PreparedOptHTask(pose2, flip_NHQ=False).snapshot()
    pose2.inter_block_bondsep.bondsep[0, 0] = 99
    with pytest.raises(ValueError, match="inter_block_bondsep"):
        PreparedOptHTask(pose2, flip_NHQ=False, state=state2)


def test_prepared_opth_rejects_unhashable_snapshot_annotation_name(torch_device):
    import numpy

    class _UnhashableStr(str):
        __hash__ = None

    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    state = PreparedOptHTask(pose, flip_NHQ=False).snapshot()
    owner, pairs = state["annotations"][0]
    for bad_name in ([], _UnhashableStr("bogus")):
        anns = list(state["annotations"])
        anns[0] = (owner, ((bad_name, 1),))
        with pytest.raises(ValueError, match="unsupported annotation attribute"):
            PreparedOptHTask(pose, flip_NHQ=False, state={**state, "annotations": anns})

    np_anns = list(state["annotations"])
    np_anns[0] = (owner, tuple((numpy.str_(k), v) for k, v in pairs))
    restored = PreparedOptHTask(
        pose, flip_NHQ=False, state={**state, "annotations": np_anns}
    )
    restored.bind(pose)


def test_prepared_opth_rejects_non_tensor_bondsep(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    bad = pose.replace(inter_block_bondsep="not-a-bondsep")
    with pytest.raises(ValueError, match="inter_block_bondsep"):
        PreparedOptHTask(bad, flip_NHQ=False)


def test_prepared_opth_rejects_mutated_derived_caches_in_batch(torch_device):
    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    # Populate all derived int64 caches on a live pose before mutating one.
    _ = pose.block_coord_offset64
    _ = pose.block_type_ind64
    _ = pose.inter_residue_connections64
    _ = pose.chain_id64
    prepared.bind(pose)

    pose.chain_id64[0, 0] = 99
    with pytest.raises(ValueError, match="chain_id64"):
        prepared.bind(pose)


def test_prepared_opth_rejects_none_required_topology_and_aliased_mutation(
    torch_device,
):
    import copy

    pose = extended_pose_stack_from_sequences("LSVA", device=torch_device).replace()
    for field in ("block_coord_offset", "inter_residue_connections", "block_type_ind"):
        with pytest.raises(ValueError, match=field):
            PreparedOptHTask(pose.replace(**{field: None}), flip_NHQ=False)

    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    orig = int(pose.block_type_ind[0, 0])
    alias = copy.copy(pose.block_type_ind)
    alias[0, 0] = orig + 1
    snap = prepared.snapshot()
    assert int(snap["topology"]["block_type_ind"][0, 0]) == orig
    pose._i64_cache.clear()
    _ = pose.block_type_ind64
    with pytest.raises(ValueError, match="block_type_ind64"):
        prepared.bind(pose)
