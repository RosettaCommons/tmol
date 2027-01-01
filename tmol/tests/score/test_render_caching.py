"""Tests for on-device RefEnergyTerm attributes and whole-pose render caching."""

import attr
import pytest
import torch
from torch.testing import assert_close

import tmol
from tmol import (
    ConstraintSet,
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
)
from tmol.score import ConstraintEnergyTerm, RefEnergyTerm
from tmol.score._score_function import _WHOLE_POSE_CACHE_MAXSIZE
from tmol_core.scoring.ref import reference_energies


def _assert_exact(actual, expected):
    assert_close(actual, expected, atol=0.0, rtol=0.0)


def _assert_near(actual, expected, tol=1e-5):
    assert_close(actual, expected, atol=tol, rtol=tol)


def _ext_pose(seq, device):
    return tmol.extended_pose_stack_from_sequences(seq, device=device)


def _bool_mask(values, device):
    return torch.tensor([values], dtype=torch.bool, device=device)


def _beta_sfxn(db, device, constraint_weight=None):
    sfxn = beta2016_score_function(device=device, param_db=db)
    if constraint_weight is not None:
        sfxn.set_weight(ScoreType.constraint, constraint_weight)
    return sfxn


def _single_term_sfxn(db, device, score_type, weight=1.0):
    sfxn = ScoreFunction(param_db=db, device=device)
    sfxn.set_weight(score_type, weight)
    return sfxn


def _single_constraint(device, fn, atoms, params):
    return ConstraintSet.create_empty(1, device=device).add_constraints(
        fn,
        torch.tensor(atoms, dtype=torch.int32, device=device),
        torch.tensor(params, dtype=torch.float32, device=device),
    )


def _harmonic_cs(device, params, atoms=(((0, 0, 1), (0, 3, 1)),)):
    return _single_constraint(device, ConstraintEnergyTerm.harmonic, atoms, params)


def _render(sfxn, pose, **kw):
    return sfxn.render_whole_pose_scoring_module(pose, **kw)


def _score(sfxn, pose, **kw):
    return _render(sfxn, pose, **kw)(pose.coords)


def _fresh_score(db, device, pose, constraint_weight=None, **render_kw):
    return _score(_beta_sfxn(db, device, constraint_weight), pose, **render_kw)


def test_ref_energy_on_device_matches_host_reference_energies(
    default_database, torch_device
):
    poses = [_ext_pose(seq, torch_device) for seq in ("LSVA", "ACDEFGH")]
    pose_stack = PoseStackBuilder.from_poses(poses, device=torch_device)
    assert (pose_stack.block_type_ind < 0).any()
    term = RefEnergyTerm(default_database, device=torch_device)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    block_vals, pose_vals, vals = term.get_score_term_attributes(pose_stack)
    exp_blocks, exp_poses = reference_energies(
        pose_stack.block_type_ind.detach().cpu().numpy(), vals.detach().cpu().numpy()
    )
    assert block_vals.device == torch_device and pose_vals.device == torch_device
    _assert_exact(block_vals, torch.as_tensor(exp_blocks, device=torch_device))
    _assert_exact(
        pose_vals, torch.as_tensor(exp_poses, device=torch_device).unsqueeze(0)
    )


def test_whole_pose_render_cache_isolation_and_invalidation(
    default_database, torch_device
):
    pose_a, pose_b = _ext_pose("LSVA", torch_device), _ext_pose("ISVA", torch_device)
    sfxn = _beta_sfxn(default_database, torch_device)
    sc1, sc2 = _render(sfxn, pose_a), _render(sfxn, pose_a)
    assert len(sfxn._whole_pose_cache) == 1 and sc1 is not sc2
    _assert_exact(sc1(pose_a.coords), sc2(pose_a.coords))

    # Coordinate-only replacement still hits the topology cache.
    shifted = pose_a.replace(coords=pose_a.coords + 0.1)
    sc_shifted = _render(sfxn, shifted)
    assert len(sfxn._whole_pose_cache) == 1
    _assert_exact(sc_shifted(shifted.coords), sc1(shifted.coords))

    # Distinct same-shape poses coexist in the LRU without thrashing.
    sc_b = _render(sfxn, pose_b)
    assert len(sfxn._whole_pose_cache) == 2
    assert not torch.allclose(sc_b(pose_b.coords), sc1(pose_a.coords))

    # Hooks and Ref parameter mutations on one clone must not leak to siblings or future renders.
    hook_calls = 0

    def bump(module, inputs, output):
        nonlocal hook_calls
        hook_calls += 1
        return output + 3.0

    ref1 = next(t for t in sc1.term_modules if t.classname == "Ref")
    with ref1.register_forward_hook(bump):
        base = sc2(pose_a.coords)
        assert hook_calls == 0
        hooked = sc1(pose_a.coords)
        assert hook_calls == 1
        assert_close(hooked, base + 3.0 * sfxn.get_weight(ScoreType.ref))

    with torch.no_grad():
        ref1.term_parameters[1].add_(5.0)
    sc3 = _render(sfxn, pose_a)
    _assert_exact(sc3(pose_a.coords), sc2(pose_a.coords))

    # Weight changes update new renders without mutating previously rendered scorers.
    before_w = sc3(pose_a.coords)
    sfxn.set_weight(ScoreType.ref, float(sfxn.get_weight(ScoreType.ref)) + 1.0)
    sc_rew = _render(sfxn, pose_a)
    _assert_exact(sc3(pose_a.coords), before_w)
    assert not torch.allclose(sc_rew(pose_a.coords), before_w)

    # In-place topology edits invalidate the cached entry.
    mutated = pose_a.clone()
    before_mut = _score(sfxn, mutated)
    mutated.block_type_ind.copy_(pose_b.block_type_ind)
    assert not torch.allclose(before_mut, _score(sfxn, mutated))


def test_whole_pose_render_cache_respects_option_and_ref_override_edits(
    default_database, torch_device
):
    pose = _ext_pose("LSVA", torch_device)
    sfxn = _single_term_sfxn(default_database, torch_device, ScoreType.ref)
    override = {"LEU": 10.0}
    sfxn.set_options({"ref_weights": override})
    first = _score(sfxn, pose)
    override["LEU"] = 25.0
    assert_close(_score(sfxn, pose), first + 15.0)


def test_whole_pose_render_cache_is_bounded(default_database, torch_device):
    sfxn = _single_term_sfxn(default_database, torch_device, ScoreType.ref)
    base = _ext_pose("LSVA", torch_device)
    for _ in range(_WHOLE_POSE_CACHE_MAXSIZE + 4):
        _render(sfxn, base.clone())
    assert len(sfxn._whole_pose_cache) == _WHOLE_POSE_CACHE_MAXSIZE


def test_whole_pose_render_cache_constrained_and_masked_invalidation(
    default_database, torch_device
):
    pose = _ext_pose("ACDEFGH", torch_device)
    sfxn = _beta_sfxn(default_database, torch_device, constraint_weight=1.0)

    # Constrained pose: cache hit across renders and weight ramps.
    cs1 = _harmonic_cs(torch_device, [[5.0, 2.0]])
    cpose1 = pose.replace(constraint_set=cs1)
    sc1, sc2 = _render(sfxn, cpose1), _render(sfxn, cpose1)
    assert len(sfxn._whole_pose_cache) == 1 and sc1 is not sc2
    e_w1 = sc1(cpose1.coords)
    _assert_exact(e_w1, sc2(cpose1.coords))

    sfxn.set_weight(ScoreType.constraint, 2.5)
    sc_ramp = _render(sfxn, cpose1)
    assert len(sfxn._whole_pose_cache) == 1
    assert not torch.allclose(sc_ramp(cpose1.coords), e_w1)

    # In-place constraint parameter mutation invalidates cached template.
    before_mut = sc_ramp(cpose1.coords)
    cs1.constraint_params[0, 0] = 50.0
    sc_after = _render(sfxn, cpose1)
    assert not torch.allclose(sc_after(cpose1.coords), before_mut)

    # Swapping ConstraintSet misses the previous entry.
    cpose2 = pose.replace(constraint_set=_harmonic_cs(torch_device, [[1.0, 2.0]]))
    assert not torch.allclose(_score(sfxn, cpose2), sc_after(cpose1.coords))

    # Masked pose: cache hit on same mask / movable-only edits, miss on frozen edits or mask edits.
    sfxn_m = _beta_sfxn(default_database, torch_device)
    mask = _bool_mask([1, 1, 1, 0, 0, 0, 0], torch_device)
    m1, m2 = _render(sfxn_m, pose, movable_blocks=mask), _render(
        sfxn_m, pose, movable_blocks=mask
    )
    assert len(sfxn_m._whole_pose_cache) == 1
    _assert_exact(m1(pose.coords), m2(pose.coords))

    moved_mov = pose.coords.clone()
    moved_mov[0, : int(pose.n_ats_per_block[0, 0])] += 0.2
    pose_mov = pose.replace(coords=moved_mov)
    m3 = _render(sfxn_m, pose_mov, movable_blocks=mask)
    assert len(sfxn_m._whole_pose_cache) == 1
    _assert_near(m3(pose_mov.coords), m1(pose_mov.coords), 1e-4)

    moved_frz = pose.coords.clone()
    off6, n6 = int(pose.block_coord_offset[0, 6]), int(pose.n_ats_per_block[0, 6])
    moved_frz[0, off6 : off6 + n6] += 2.0
    pose_frz = pose.replace(coords=moved_frz)
    full_frz = _render(sfxn_m, pose_frz)
    m_frz = _render(sfxn_m, pose_frz, movable_blocks=mask)
    _assert_near(m_frz(pose_frz.coords), full_frz(pose_frz.coords), 1e-4)

    # In-place mask mutation must miss cache.
    mask_buf = mask.clone()
    mb1 = _render(sfxn_m, pose, movable_blocks=mask_buf, include_frozen_energy=False)
    mask_buf[0, 3] = True
    mb2 = _render(sfxn_m, pose, movable_blocks=mask_buf, include_frozen_energy=False)
    assert not torch.allclose(mb1(pose.coords), mb2(pose.coords))


def test_masked_render_cache_nonsequential_block_coord_offsets(
    default_database, torch_device
):
    pose = _ext_pose("ACDEFGH", torch_device)
    rev_coords = torch.zeros_like(pose.coords)
    rev_offsets = torch.empty_like(pose.block_coord_offset)
    cursor = 0
    for b in range(pose.block_type_ind.shape[1] - 1, -1, -1):
        n_at = int(pose.n_ats_per_block[0, b])
        src_off = int(pose.block_coord_offset[0, b])
        rev_offsets[0, b] = cursor
        rev_coords[0, cursor : cursor + n_at] = pose.coords[0, src_off : src_off + n_at]
        cursor += n_at
    rev_pose = pose.replace(coords=rev_coords, block_coord_offset=rev_offsets)
    mask = _bool_mask([1, 0, 0, 0, 0, 0, 0], torch_device)
    sfxn = _beta_sfxn(default_database, torch_device)
    _render(sfxn, rev_pose, movable_blocks=mask)
    assert len(sfxn._whole_pose_cache) == 1

    # Move a frozen atom (in block 6, which now sits at offset 0) by 0.25 A.
    moved_coords = rev_coords.clone()
    moved_coords[0, int(rev_offsets[0, 6])] += 0.25
    moved_pose = rev_pose.replace(coords=moved_coords)
    cached_mod = _render(sfxn, moved_pose, movable_blocks=mask)
    fresh_mod = _render(
        _beta_sfxn(default_database, torch_device), moved_pose, movable_blocks=mask
    )
    _assert_near(cached_mod(moved_pose.coords), fresh_mod(moved_pose.coords))


@pytest.mark.parametrize("bad_value", [1000.0, float("nan")], ids=["extreme", "nan"])
def test_masked_render_cache_offset_not_poisoned_by_extreme_or_nan_movable_coords(
    default_database, torch_device, bad_value
):
    pose = _ext_pose("ACDEFGH", torch_device)
    mask = _bool_mask([1, 0, 0, 0, 0, 0, 0], torch_device)
    expected = _fresh_score(default_database, torch_device, pose, movable_blocks=mask)
    sfxn = _beta_sfxn(default_database, torch_device)
    bad_coords = pose.coords.clone()
    off0 = int(pose.block_coord_offset[0, 0])
    if bad_value == bad_value:
        bad_coords[0, off0, 0] += bad_value
    else:
        bad_coords[0, off0, 0] = bad_value
    _render(sfxn, pose.replace(coords=bad_coords), movable_blocks=mask)
    restored = _score(sfxn, pose, movable_blocks=mask)
    assert torch.isfinite(restored).all()
    _assert_near(restored, expected)


def test_constraint_render_cache_detects_numpy_shared_storage_and_callback_mutation(
    default_database,
):
    device = torch.device("cpu")
    pose = _ext_pose("ACDEFGH", device)
    sfxn = _beta_sfxn(default_database, device, constraint_weight=1.0)
    cs = _harmonic_cs(device, [[5.0, 2.0]])
    cpose = pose.replace(constraint_set=cs)
    before = _score(sfxn, cpose)
    assert len(sfxn._whole_pose_cache) == 1

    # Mutate constraint_atoms via shared NumPy view (bypasses PyTorch _version).
    ver_before = cs.constraint_atoms._version
    cs.constraint_atoms.numpy()[0, 0] = [0, 5, 1]
    assert cs.constraint_atoms._version == ver_before
    after = _score(sfxn, cpose)
    fresh_sfxn = _beta_sfxn(default_database, device, constraint_weight=1.0)
    expected = _score(fresh_sfxn, cpose)
    assert not torch.allclose(after, before)
    _assert_near(after, expected)

    # Mutate a mutable constraint_functions list in place.
    cs_4p = _harmonic_cs(device, [[2.0, 5.0, 1.0, 0.5]])
    cs_list = attr.evolve(cs_4p, constraint_functions=[ConstraintEnergyTerm.harmonic])
    cpose_list = pose.replace(constraint_set=cs_list)
    before_cb = _score(sfxn, cpose_list)
    cs_list.constraint_functions[0] = ConstraintEnergyTerm.bounded
    after_cb = _score(sfxn, cpose_list)
    _assert_near(after_cb, _score(fresh_sfxn, cpose_list))
    assert not torch.allclose(after_cb, before_cb)


def test_masked_render_cache_isolates_returned_term_masks(
    default_database, torch_device
):
    pose = _ext_pose("ACDEFGH", torch_device)
    mask = _bool_mask([1, 1, 0, 0, 0, 0, 0], torch_device)
    sfxn = _beta_sfxn(default_database, torch_device)
    for include_frozen in (False, True):
        kw = dict(movable_blocks=mask, include_frozen_energy=include_frozen)
        sc1 = _render(sfxn, pose, **kw)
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
        sc2 = _render(sfxn, pose, **kw)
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
        expected = _fresh_score(default_database, torch_device, pose, **kw)
        _assert_near(sc2(pose.coords), expected)


def test_frozen_context_nonfinite_offsets_not_cached(
    ubq_pdb, default_database, torch_device
):
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=10, optimize_hydrogens=False
    )
    mask = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
    mask[0, 5:] = True
    kw = dict(movable_blocks=mask, include_frozen_energy=True)

    # (a) beta2016 with one frozen atom at 1e20 produces nonfinite offset lanes:
    # the cache must not store or reuse those nonfinite offsets.
    sfxn = _beta_sfxn(default_database, torch_device)
    orig_coords = pose.coords.clone()
    pose.coords[0, 0] = 1e20
    sc_bad = _render(sfxn, pose, **kw)
    assert not torch.isfinite(sc_bad._term_offsets).all()
    assert len(sfxn._whole_pose_cache) == 1
    entry = next(iter(sfxn._whole_pose_cache.values()))
    assert entry.term_offsets is None and entry.cached_coords is None

    # A second render at the same nonfinite-producing coords must recompute and
    # still leave cached offsets cleared; once coords recover, finite offsets
    # are cached and match a fresh score function.
    sc_bad2 = _render(sfxn, pose, **kw)
    assert not torch.isfinite(sc_bad2._term_offsets).all()
    assert entry.term_offsets is None

    pose.coords.copy_(orig_coords)
    sc_good = _render(sfxn, pose, **kw)
    assert (
        torch.isfinite(sc_good._term_offsets).all() and entry.term_offsets is not None
    )
    expected = _fresh_score(default_database, torch_device, pose, **kw)
    _assert_near(sc_good(pose.coords), expected)

    # (b) Constraint callback returning inf on render 1 then recovering to 3.0
    # on render 2 at identical coordinates must not reuse the stale inf offset.
    state = {"value": float("inf")}

    def _recovering_fn(coords, params):
        return coords[..., 0, 0] * 0.0 + state["value"]

    cpose = pose.replace(
        constraint_set=_single_constraint(
            torch_device, _recovering_fn, [[[0, 0, 0]]], [[0.0]]
        )
    )
    cs_sfxn = _single_term_sfxn(default_database, torch_device, ScoreType.constraint)
    sc_c1 = _render(cs_sfxn, cpose, **kw)
    assert not torch.isfinite(sc_c1._term_offsets).all()
    assert next(iter(cs_sfxn._whole_pose_cache.values())).term_offsets is None

    state["value"] = 3.0
    sc_c2 = _render(cs_sfxn, cpose, **kw)
    assert torch.isfinite(sc_c2._term_offsets).all()
    _assert_near(
        sc_c2(cpose.coords),
        torch.tensor([3.0], dtype=torch.float32, device=torch_device),
    )


def test_cpu_topology_numpy_view_mutation_invalidates_cache(ubq_pdb, default_database):
    cpu = torch.device("cpu")
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=cpu, residue_end=8, optimize_hydrogens=False
    )
    cs = _single_constraint(
        cpu, lambda coords, _p: coords[..., 0, 0], [[[0, 0, 0]]], [[0.0]]
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = _single_term_sfxn(default_database, cpu, ScoreType.constraint)
    e1 = _score(sfxn, pose).clone()

    # Mutate CPU block_coord_offset through a NumPy view (does not bump _version).
    ver_before = pose.block_coord_offset._version
    new_offset = int(pose.block_coord_offset[0, 1].item())
    assert new_offset != int(pose.block_coord_offset[0, 0].item())
    pose.block_coord_offset.numpy()[0, 0] = new_offset
    assert pose.block_coord_offset._version == ver_before
    e2 = _score(sfxn, pose)
    expected = _score(
        _single_term_sfxn(default_database, cpu, ScoreType.constraint), pose
    )
    _assert_near(e2, expected)
    assert not torch.allclose(e1, e2)
