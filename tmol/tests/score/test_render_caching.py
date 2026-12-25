"""Tests for on-device RefEnergyTerm attributes and whole-pose render caching."""

import torch

import tmol
from tmol import (
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
)
from tmol.score import RefEnergyTerm
from tmol.score._score_function import _WHOLE_POSE_CACHE_MAXSIZE
from tmol_core.scoring.ref import reference_energies


def test_ref_energy_on_device_matches_host_reference_energies(
    default_database, torch_device
):
    poses = [
        tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device),
        tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device),
    ]
    pose_stack = PoseStackBuilder.from_poses(poses, device=torch_device)
    assert (pose_stack.block_type_ind < 0).any()

    term = RefEnergyTerm(default_database, device=torch_device)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    block_values, pose_values, values = term.get_score_term_attributes(pose_stack)

    expected_blocks, expected_poses = reference_energies(
        pose_stack.block_type_ind.detach().cpu().numpy(),
        values.detach().cpu().numpy(),
    )
    assert block_values.device == torch_device
    assert pose_values.device == torch_device
    torch.testing.assert_close(
        block_values,
        torch.as_tensor(expected_blocks, device=torch_device),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        pose_values,
        torch.as_tensor(expected_poses, device=torch_device).unsqueeze(0),
        atol=0.0,
        rtol=0.0,
    )


def test_whole_pose_render_cache_isolation_and_invalidation(
    default_database, torch_device
):
    pose_a = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    pose_b = tmol.extended_pose_stack_from_sequences("ISVA", device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)

    scorer1 = sfxn.render_whole_pose_scoring_module(pose_a)
    scorer2 = sfxn.render_whole_pose_scoring_module(pose_a)
    assert len(sfxn._whole_pose_cache) == 1
    assert scorer1 is not scorer2
    torch.testing.assert_close(
        scorer1(pose_a.coords), scorer2(pose_a.coords), atol=0.0, rtol=0.0
    )

    # Coordinate-only replacement still hits the topology cache.
    shifted = pose_a.replace(coords=pose_a.coords + 0.1)
    scorer_shifted = sfxn.render_whole_pose_scoring_module(shifted)
    assert len(sfxn._whole_pose_cache) == 1
    torch.testing.assert_close(
        scorer_shifted(shifted.coords), scorer1(shifted.coords), atol=0.0, rtol=0.0
    )

    # Distinct same-shape poses coexist in the LRU without thrashing.
    scorer_b = sfxn.render_whole_pose_scoring_module(pose_b)
    assert len(sfxn._whole_pose_cache) == 2
    assert not torch.allclose(scorer_b(pose_b.coords), scorer1(pose_a.coords))

    # Hooks and Ref parameter mutations on one clone must not leak to siblings or future renders.
    hook_calls = 0

    def bump(module, inputs, output):
        nonlocal hook_calls
        hook_calls += 1
        return output + 3.0

    ref1 = next(t for t in scorer1.term_modules if t.classname == "Ref")
    with ref1.register_forward_hook(bump):
        base = scorer2(pose_a.coords)
        assert hook_calls == 0
        hooked = scorer1(pose_a.coords)
        assert hook_calls == 1
        torch.testing.assert_close(hooked, base + 3.0 * sfxn.get_weight(ScoreType.ref))

    with torch.no_grad():
        ref1.term_parameters[1].add_(5.0)
    scorer3 = sfxn.render_whole_pose_scoring_module(pose_a)
    torch.testing.assert_close(
        scorer3(pose_a.coords), scorer2(pose_a.coords), atol=0.0, rtol=0.0
    )

    # Weight changes update new renders without mutating previously rendered scorers.
    before_weight_change = scorer3(pose_a.coords)
    old_ref_w = float(sfxn.get_weight(ScoreType.ref))
    sfxn.set_weight(ScoreType.ref, old_ref_w + 1.0)
    scorer_reweighted = sfxn.render_whole_pose_scoring_module(pose_a)
    torch.testing.assert_close(
        scorer3(pose_a.coords), before_weight_change, atol=0.0, rtol=0.0
    )
    assert not torch.allclose(scorer_reweighted(pose_a.coords), before_weight_change)

    # In-place topology edits invalidate the cached entry.
    mutated = pose_a.clone()
    before_mut = sfxn.render_whole_pose_scoring_module(mutated)(mutated.coords)
    mutated.block_type_ind.copy_(pose_b.block_type_ind)
    after_mut = sfxn.render_whole_pose_scoring_module(mutated)(mutated.coords)
    assert not torch.allclose(before_mut, after_mut)


def test_whole_pose_render_cache_respects_option_and_ref_override_edits(
    default_database, torch_device
):
    pose = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.ref, 1.0)

    override = {"LEU": 10.0}
    sfxn.set_options({"ref_weights": override})
    first = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)

    override["LEU"] = 25.0
    second = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(second, first + 15.0)


def test_whole_pose_render_cache_is_bounded(default_database, torch_device):
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.ref, 1.0)
    base = tmol.extended_pose_stack_from_sequences("LSVA", device=torch_device)
    for _ in range(_WHOLE_POSE_CACHE_MAXSIZE + 4):
        sfxn.render_whole_pose_scoring_module(base.clone())
    assert len(sfxn._whole_pose_cache) == _WHOLE_POSE_CACHE_MAXSIZE


def test_whole_pose_render_cache_constrained_and_masked_invalidation(
    default_database, torch_device
):
    from tmol import ConstraintSet
    from tmol.score import ConstraintEnergyTerm

    pose = tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    sfxn.set_weight(ScoreType.constraint, 1.0)

    # Constrained pose: cache hit across renders and weight ramps.
    cs1 = ConstraintSet.create_empty(1, device=torch_device).add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 3, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[5.0, 2.0]], dtype=torch.float32, device=torch_device),
    )
    cpose1 = pose.replace(constraint_set=cs1)
    sc1 = sfxn.render_whole_pose_scoring_module(cpose1)
    sc2 = sfxn.render_whole_pose_scoring_module(cpose1)
    assert len(sfxn._whole_pose_cache) == 1
    assert sc1 is not sc2
    e_w1 = sc1(cpose1.coords)
    torch.testing.assert_close(e_w1, sc2(cpose1.coords), atol=0.0, rtol=0.0)

    sfxn.set_weight(ScoreType.constraint, 2.5)
    sc_ramp = sfxn.render_whole_pose_scoring_module(cpose1)
    assert len(sfxn._whole_pose_cache) == 1
    assert not torch.allclose(sc_ramp(cpose1.coords), e_w1)

    # In-place constraint parameter mutation invalidates cached template.
    before_mut = sc_ramp(cpose1.coords)
    cs1.constraint_params[0, 0] = 50.0
    sc_after_mut = sfxn.render_whole_pose_scoring_module(cpose1)
    assert not torch.allclose(sc_after_mut(cpose1.coords), before_mut)

    # Swapping ConstraintSet misses the previous entry.
    cs2 = ConstraintSet.create_empty(1, device=torch_device).add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 3, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[1.0, 2.0]], dtype=torch.float32, device=torch_device),
    )
    cpose2 = pose.replace(constraint_set=cs2)
    sc_swap = sfxn.render_whole_pose_scoring_module(cpose2)
    assert not torch.allclose(sc_swap(cpose2.coords), sc_after_mut(cpose1.coords))

    # Masked pose: cache hit on same mask / movable-only edits, miss on frozen edits or mask edits.
    sfxn_m = beta2016_score_function(device=torch_device, param_db=default_database)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool, device=torch_device)
    m1 = sfxn_m.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    m2 = sfxn_m.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    assert len(sfxn_m._whole_pose_cache) == 1
    torch.testing.assert_close(m1(pose.coords), m2(pose.coords), atol=0.0, rtol=0.0)

    moved_movable = pose.coords.clone()
    n0 = int(pose.n_ats_per_block[0, 0])
    moved_movable[0, :n0] += 0.2
    pose_mov = pose.replace(coords=moved_movable)
    m3 = sfxn_m.render_whole_pose_scoring_module(pose_mov, movable_blocks=mask)
    assert len(sfxn_m._whole_pose_cache) == 1
    torch.testing.assert_close(
        m3(pose_mov.coords), m1(pose_mov.coords), atol=1e-4, rtol=1e-4
    )

    moved_frozen = pose.coords.clone()
    off6 = int(pose.block_coord_offset[0, 6])
    n6 = int(pose.n_ats_per_block[0, 6])
    moved_frozen[0, off6 : off6 + n6] += 2.0
    pose_frz = pose.replace(coords=moved_frozen)
    full_frz = sfxn_m.render_whole_pose_scoring_module(pose_frz)
    m_frz = sfxn_m.render_whole_pose_scoring_module(pose_frz, movable_blocks=mask)
    torch.testing.assert_close(
        m_frz(pose_frz.coords), full_frz(pose_frz.coords), atol=1e-4, rtol=1e-4
    )

    # In-place mask mutation must miss cache.
    mask_buf = mask.clone()
    mb1 = sfxn_m.render_whole_pose_scoring_module(
        pose, movable_blocks=mask_buf, include_frozen_energy=False
    )
    mask_buf[0, 3] = True
    mb2 = sfxn_m.render_whole_pose_scoring_module(
        pose, movable_blocks=mask_buf, include_frozen_energy=False
    )
    assert not torch.allclose(mb1(pose.coords), mb2(pose.coords))


def test_masked_render_cache_nonsequential_block_coord_offsets(
    default_database, torch_device
):
    pose = tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device)
    n_blocks = pose.block_type_ind.shape[1]
    rev_coords = torch.zeros_like(pose.coords)
    rev_offsets = torch.empty_like(pose.block_coord_offset)
    cursor = 0
    for b in range(n_blocks - 1, -1, -1):
        n_at = int(pose.n_ats_per_block[0, b])
        src_off = int(pose.block_coord_offset[0, b])
        rev_offsets[0, b] = cursor
        rev_coords[0, cursor : cursor + n_at] = pose.coords[0, src_off : src_off + n_at]
        cursor += n_at
    rev_pose = pose.replace(
        coords=rev_coords,
        block_coord_offset=rev_offsets,
    )

    mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool, device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    sfxn.render_whole_pose_scoring_module(rev_pose, movable_blocks=mask)
    assert len(sfxn._whole_pose_cache) == 1

    # Move a frozen atom (in block 6, which now sits at offset 0) by 0.25 A.
    moved_coords = rev_coords.clone()
    off6 = int(rev_offsets[0, 6])
    moved_coords[0, off6] += 0.25
    moved_pose = rev_pose.replace(coords=moved_coords)

    cached_mod = sfxn.render_whole_pose_scoring_module(moved_pose, movable_blocks=mask)
    fresh_sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    fresh_mod = fresh_sfxn.render_whole_pose_scoring_module(
        moved_pose, movable_blocks=mask
    )
    torch.testing.assert_close(
        cached_mod(moved_pose.coords),
        fresh_mod(moved_pose.coords),
        atol=1e-5,
        rtol=1e-5,
    )


def test_masked_render_cache_offset_not_poisoned_by_extreme_or_nan_movable_coords(
    default_database, torch_device
):
    pose = tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device)
    mask = torch.tensor([[1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool, device=torch_device)
    fresh_sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    expected = fresh_sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)(
        pose.coords
    )

    # Case 1: 1,000 A displaced movable atom then restored finite coordinates.
    sfxn_ext = beta2016_score_function(device=torch_device, param_db=default_database)
    ext_coords = pose.coords.clone()
    off0 = int(pose.block_coord_offset[0, 0])
    ext_coords[0, off0, 0] += 1000.0
    sfxn_ext.render_whole_pose_scoring_module(
        pose.replace(coords=ext_coords), movable_blocks=mask
    )
    restored_ext = sfxn_ext.render_whole_pose_scoring_module(pose, movable_blocks=mask)(
        pose.coords
    )
    assert torch.isfinite(restored_ext).all()
    torch.testing.assert_close(restored_ext, expected, atol=1e-5, rtol=1e-5)

    # Case 2: NaN movable atom then restored finite coordinates.
    sfxn_nan = beta2016_score_function(device=torch_device, param_db=default_database)
    nan_coords = pose.coords.clone()
    nan_coords[0, off0, 0] = float("nan")
    sfxn_nan.render_whole_pose_scoring_module(
        pose.replace(coords=nan_coords), movable_blocks=mask
    )
    restored_nan = sfxn_nan.render_whole_pose_scoring_module(pose, movable_blocks=mask)(
        pose.coords
    )
    assert torch.isfinite(restored_nan).all()
    torch.testing.assert_close(restored_nan, expected, atol=1e-5, rtol=1e-5)


def test_constraint_render_cache_detects_numpy_shared_storage_and_callback_mutation(
    default_database,
):
    from tmol import ConstraintSet
    from tmol.score import ConstraintEnergyTerm

    device = torch.device("cpu")
    pose = tmol.extended_pose_stack_from_sequences("ACDEFGH", device=device)
    sfxn = beta2016_score_function(device=device, param_db=default_database)
    sfxn.set_weight(ScoreType.constraint, 1.0)

    cs = ConstraintSet.create_empty(1, device=device).add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 3, 1]]], dtype=torch.int32, device=device),
        torch.tensor([[5.0, 2.0]], dtype=torch.float32, device=device),
    )
    cpose = pose.replace(constraint_set=cs)
    before = sfxn.render_whole_pose_scoring_module(cpose)(cpose.coords)
    assert len(sfxn._whole_pose_cache) == 1

    # Mutate constraint_atoms via shared NumPy view (bypasses PyTorch _version).
    ver_before = cs.constraint_atoms._version
    cs.constraint_atoms.numpy()[0, 0] = [0, 5, 1]
    assert cs.constraint_atoms._version == ver_before

    after = sfxn.render_whole_pose_scoring_module(cpose)(cpose.coords)
    fresh_sfxn = beta2016_score_function(device=device, param_db=default_database)
    fresh_sfxn.set_weight(ScoreType.constraint, 1.0)
    expected = fresh_sfxn.render_whole_pose_scoring_module(cpose)(cpose.coords)
    assert not torch.allclose(after, before)
    torch.testing.assert_close(after, expected, atol=1e-5, rtol=1e-5)

    # Mutate a mutable constraint_functions list in place.
    import attr

    cs_4p = ConstraintSet.create_empty(1, device=device).add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 3, 1]]], dtype=torch.int32, device=device),
        torch.tensor([[2.0, 5.0, 1.0, 0.5]], dtype=torch.float32, device=device),
    )
    cs_list = attr.evolve(cs_4p, constraint_functions=[ConstraintEnergyTerm.harmonic])
    cpose_list = pose.replace(constraint_set=cs_list)
    before_cb = sfxn.render_whole_pose_scoring_module(cpose_list)(cpose_list.coords)
    cs_list.constraint_functions[0] = ConstraintEnergyTerm.bounded
    after_cb = sfxn.render_whole_pose_scoring_module(cpose_list)(cpose_list.coords)
    expected_cb = fresh_sfxn.render_whole_pose_scoring_module(cpose_list)(
        cpose_list.coords
    )
    torch.testing.assert_close(after_cb, expected_cb, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(after_cb, before_cb)


def test_masked_render_cache_isolates_returned_term_masks(
    default_database, torch_device
):
    pose = tmol.extended_pose_stack_from_sequences("ACDEFGH", device=torch_device)
    mask = torch.tensor([[1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool, device=torch_device)
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)

    for include_frozen in (False, True):
        sc1 = sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=mask, include_frozen_energy=include_frozen
        )
        base1 = sc1._masked if include_frozen else sc1
        cart1 = next(m for m in base1.term_modules if m.classname == "CartBonded")
        slot = cart1._movable_blocks_slot
        assert slot is not None
        assert (
            cart1.term_parameters[slot].data.data_ptr()
            == base1.movable_blocks.data_ptr()
        )

        # Mutate the returned CartBonded term's movement mask in place.
        cart1.term_parameters[slot].data.zero_()

        sc2 = sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=mask, include_frozen_energy=include_frozen
        )
        base2 = sc2._masked if include_frozen else sc2
        cart2 = next(m for m in base2.term_modules if m.classname == "CartBonded")
        assert torch.equal(cart2.term_parameters[slot].data, mask.to(torch.int32))
        assert (
            cart2.term_parameters[slot].data.data_ptr()
            == base2.movable_blocks.data_ptr()
        )
        assert (
            cart2.term_parameters[slot].data.data_ptr()
            != cart1.term_parameters[slot].data.data_ptr()
        )

        fresh_sfxn = beta2016_score_function(
            device=torch_device, param_db=default_database
        )
        expected = fresh_sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=mask, include_frozen_energy=include_frozen
        )(pose.coords)
        torch.testing.assert_close(sc2(pose.coords), expected, atol=1e-5, rtol=1e-5)


def test_frozen_context_nonfinite_offsets_not_cached(
    ubq_pdb, default_database, torch_device
):
    from tmol import ConstraintSet

    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=10, optimize_hydrogens=False
    )
    mask = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
    mask[0, 5:] = True

    # (a) beta2016 with one frozen atom at 1e20 produces nonfinite offset lanes:
    # the cache must not store or reuse those nonfinite offsets.
    sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    orig_coords = pose.coords.clone()
    pose.coords[0, 0] = 1e20
    sc_bad = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=mask, include_frozen_energy=True
    )
    assert not torch.isfinite(sc_bad._term_offsets).all()
    assert len(sfxn._whole_pose_cache) == 1
    entry = next(iter(sfxn._whole_pose_cache.values()))
    assert entry.term_offsets is None
    assert entry.cached_coords is None

    # A second render at the same nonfinite-producing coords must recompute and
    # still leave cached offsets cleared; once coords recover, finite offsets
    # are cached and match a fresh score function.
    sc_bad2 = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=mask, include_frozen_energy=True
    )
    assert not torch.isfinite(sc_bad2._term_offsets).all()
    assert entry.term_offsets is None

    pose.coords.copy_(orig_coords)
    sc_good = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=mask, include_frozen_energy=True
    )
    assert torch.isfinite(sc_good._term_offsets).all()
    assert entry.term_offsets is not None
    fresh_sfxn = beta2016_score_function(device=torch_device, param_db=default_database)
    expected = fresh_sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=mask, include_frozen_energy=True
    )(pose.coords)
    torch.testing.assert_close(sc_good(pose.coords), expected, atol=1e-5, rtol=1e-5)

    # (b) Constraint callback returning inf on render 1 then recovering to 3.0
    # on render 2 at identical coordinates must not reuse the stale inf offset.
    state = {"value": float("inf")}

    def _recovering_fn(coords, params):
        return coords[..., 0, 0] * 0.0 + state["value"]

    cs = ConstraintSet.create_empty(1, device=torch_device).add_constraints(
        _recovering_fn,
        torch.tensor([[[0, 0, 0]]], dtype=torch.int32, device=torch_device),
        torch.zeros((1, 1), dtype=torch.float32, device=torch_device),
    )
    constrained_pose = pose.replace(constraint_set=cs)
    cs_sfxn = ScoreFunction(param_db=default_database, device=torch_device)
    cs_sfxn.set_weight(ScoreType.constraint, 1.0)

    sc_c1 = cs_sfxn.render_whole_pose_scoring_module(
        constrained_pose, movable_blocks=mask, include_frozen_energy=True
    )
    assert not torch.isfinite(sc_c1._term_offsets).all()
    cs_entry = next(iter(cs_sfxn._whole_pose_cache.values()))
    assert cs_entry.term_offsets is None

    state["value"] = 3.0
    sc_c2 = cs_sfxn.render_whole_pose_scoring_module(
        constrained_pose, movable_blocks=mask, include_frozen_energy=True
    )
    assert torch.isfinite(sc_c2._term_offsets).all()
    torch.testing.assert_close(
        sc_c2(constrained_pose.coords),
        torch.tensor([3.0], dtype=torch.float32, device=torch_device),
        atol=1e-5,
        rtol=1e-5,
    )


def test_cpu_topology_numpy_view_mutation_invalidates_cache(ubq_pdb, default_database):
    from tmol import ConstraintSet

    cpu = torch.device("cpu")
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=cpu, residue_end=8, optimize_hydrogens=False
    )

    def _x_coord_fn(coords, params):
        return coords[..., 0, 0]

    cs = ConstraintSet.create_empty(1, device=cpu).add_constraints(
        _x_coord_fn,
        torch.tensor([[[0, 0, 0]]], dtype=torch.int32, device=cpu),
        torch.zeros((1, 1), dtype=torch.float32, device=cpu),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = ScoreFunction(param_db=default_database, device=cpu)
    sfxn.set_weight(ScoreType.constraint, 1.0)

    sc1 = sfxn.render_whole_pose_scoring_module(pose)
    e1 = sc1(pose.coords).clone()

    # Mutate CPU block_coord_offset through a NumPy view (does not bump _version).
    ver_before = pose.block_coord_offset._version
    new_offset = int(pose.block_coord_offset[0, 1].item())
    assert new_offset != int(pose.block_coord_offset[0, 0].item())
    pose.block_coord_offset.numpy()[0, 0] = new_offset
    assert pose.block_coord_offset._version == ver_before

    sc2 = sfxn.render_whole_pose_scoring_module(pose)
    e2 = sc2(pose.coords)
    fresh_sfxn = ScoreFunction(param_db=default_database, device=cpu)
    fresh_sfxn.set_weight(ScoreType.constraint, 1.0)
    expected = fresh_sfxn.render_whole_pose_scoring_module(pose)(pose.coords)
    torch.testing.assert_close(e2, expected, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(e1, e2)
