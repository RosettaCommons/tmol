"""Sampling and packing covalently linked groups as a single unit."""

import numpy as np
import pytest

from tests.scientific.score import single_term
from tmol_core.pack.task import SetPackerTask
from tmol_core.runtime import to_numpy
from . import pack_and_check_score, packing_driver
from .groups import (
    FIXTURES,
    assert_geometry,
    linked_pose,
    masked_task,
    find_groups,
    group_counts,
    group_pose,
    group_task,
    linkage_lengths,
)


def _build_rots(api, pose, db, task):
    st = SetPackerTask.from_packer_task(task)
    return api.pack.build_rotamers(pose, st, db.chemical)


def _fixture_task(fixture, device):
    pose, ctx = group_pose(FIXTURES[fixture], device)
    db = ctx.parameter_database
    task, sampler = group_task(pose, db)
    return pose, db, task, sampler


@pytest.mark.parametrize("fixture", ["biotin", "free", "cycle", "external"])
def test_reused_sampler_keeps_real_pose_groups_independent(
    backend, api, device, fixture
):
    from tmol_core.pose.builder import _lockstep_group_for_block

    loader = group_pose if fixture == "biotin" else linked_pose
    first, ctx = loader(FIXTURES[fixture] if fixture == "biotin" else fixture, device)
    grp = find_groups(first)[0]
    bt = first.block_type(0, grp.anchor)
    # Distinct backbone angles expose collisions keyed only by block number.
    sec = first.clone()
    n = int(sec.block_coord_offset[0, grp.anchor]) + bt.atom_to_idx["N"]
    c = to_numpy(sec.coords).copy()
    c[0, n, 0] += 0.2
    sec, db = sec.replace(coords=backend.array(c)), ctx.parameter_database
    _, shared = group_task(first, db)

    def build(pose):
        task, s = group_task(pose, db, sampler=shared)
        assert s is shared
        return _build_rots(api, pose, db, task)

    def anchor_xyz(r):
        lo = int(r.coord_offset_for_rot[int(r.rot_offset_for_block[0, grp.anchor])])
        return to_numpy(r.coords[lo : lo + len(bt.atoms)])

    indiv = [build(p)[1] for p in (first, sec)]
    assert not np.allclose(*map(anchor_xyz, indiv))
    batch, rots = build(api.PoseStackBuilder.from_poses([first, sec], device=device))
    ids = _lockstep_group_for_block(batch, rots)
    for p, ref in enumerate(indiv):
        backend.assert_close(rots.n_rots_for_block[p], ref.n_rots_for_block[0])
        c_p = rots.coords[rots.pose_ind_for_atom == p]
        backend.assert_close(c_p, ref.coords, rtol=2e-5, atol=2e-5)
        assert bool((ids[p, list(grp.blocks)] == p).all())


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_every_member_of_a_group_gets_the_same_rotamers(fixture, api, device):
    """Rotamer k of each member is group conformer k, so the counts must agree."""
    pose, db, task, _ = _fixture_task(fixture, device)
    pose, rots = _build_rots(api, pose, db, task)
    groups = find_groups(pose)
    assert groups, "the fixture is supposed to have a conjugated group"
    for g in groups:
        counts = set(group_counts(rots, g))
        assert len(counts) == 1, f"anchor {g.anchor} disagree on counts: {counts}"
        assert counts.pop() > 1, "the group should be sampled, not frozen"


def test_distance_constraint_pairs_only_matching_group_conformers(api, backend, device):
    pose, db, task, _ = _fixture_task("biotin", device)
    task.set_chi_sample_budget(128, 64)
    pose, rots = _build_rots(api, pose, db, task)
    grp = rots.correlated_groups[0]
    a, b = sorted(grp.blocks)[:2]
    sc = single_term(api, db, device, "constraint")
    (term,) = sc.all_terms()
    cs = api.ConstraintSet.create_empty(n_poses=1, device=device).add_constraints(
        term.harmonic,
        backend.array([[[0, a, 0], [0, b, 0]]], np.int32),
        backend.array([[0.0, 1.0]], np.float32),
    )
    mod = sc.render_rotamer_scoring_module(pose.replace(constraint_set=cs), rots)
    vals, (_, i, j) = backend.sparse_scores(mod, rots.coords)
    n = group_counts(rots, grp)[0]
    assert n > 1
    st = to_numpy(rots.rot_offset_for_block)[0]
    np.testing.assert_array_equal(i, st[a] + np.arange(n))
    np.testing.assert_array_equal(j, st[b] + np.arange(n))
    xyz = to_numpy(rots.coords)[to_numpy(rots.coord_offset_for_rot)]
    np.testing.assert_allclose(vals, ((xyz[i] - xyz[j]) ** 2).sum(-1), rtol=2e-6)


def test_a_group_is_sampled_as_the_product_of_its_parts(api, device):
    """The count is the anchor's library rotamers times the tree's conformers."""
    pose, _, task, sampler = _fixture_task("biotin", device)
    set_task, pbt = SetPackerTask.from_packer_task(task), pose.packed_block_types
    # Per-type annotation must precede packed annotation when querying chi directly.
    for rt in pbt.active_block_types:
        sampler.library_sampler.annotate_residue_type(rt)
    sampler.library_sampler.annotate_packed_block_types(pbt)
    anchor_chi = sampler.anchor_library_chi(pose, set_task, find_groups(pose))
    enum = sampler.group_conformers(pose, anchor_chi)
    assert enum, "the fixture is supposed to have a sampled group"
    lim = max(sampler.chi_sample_expanded_limit, sampler.chi_sample_limit)
    for grp, cols, confs in enum:
        assert any(
            c[0] == 0 for c in cols
        ), "the anchor's own chi belong in the product"
        grid = confs[:-1]
        uniq = [
            np.unique(grid[:, i]).size
            for i, (owner, _name, _b, _c) in enumerate(cols)
            if owner != 0
        ]
        n_tree = int(np.prod(uniq, dtype=int))
        assert grid.shape[0] % n_tree == 0 and confs.shape[1] == len(cols)
        assert confs.shape[0] * len(grp.blocks) <= lim
        # Explicit task budget survives conversion without mutating the shared sampler.
        task.set_chi_sample_budget(1, 1)
        rest = SetPackerTask.from_packer_task(task)
        assert rest.chi_sample_budget == (1, 1)
        with pytest.raises(ValueError, match="Sampling budget"):
            sampler.group_conformers(pose, anchor_chi, rest.chi_sample_budget)
        assert sampler.chi_sample_limit == 1000


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_bond_survives_packing(fixture, api, device):
    """Every bond joining a group's blocks keeps its length through a pack."""
    pose, ctx = group_pose(FIXTURES[fixture], device)
    db = ctx.parameter_database
    sfxn = api.beta2016_score_function(device=device, param_db=db)
    groups = find_groups(pose)
    before = linkage_lengths(pose, groups)
    task, _ = group_task(pose, db)
    after = linkage_lengths(api.pack_rotamers(pose, sfxn, task, verbose=False), groups)
    for k, v in before.items():
        msg = f"bond {k} changed from {v:.3f} to {after[k]:.3f} A"
        assert after[k] == pytest.approx(v, abs=1e-2), msg


def _pack_group(backend, pose, context, task=None):
    db = context.parameter_database
    sc = backend.api().beta2016_score_function(device=pose.device, param_db=db)
    grouped = task is None
    if grouped:
        task, _ = group_task(pose, db)
    return pack_and_check_score(backend, pose, sc, task, grouped=grouped)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_packers_energy_matches_what_the_pose_scores(fixture, backend):
    """Folding a group onto one representative must count each pair once."""
    pose, ctx = group_pose(FIXTURES[fixture], backend.device)
    _pack_group(backend, pose, ctx)


@pytest.mark.parametrize("chemistry", ["biotin", "dna", "peptide_inhibitor_7zv5"])
def test_default_relax_samples_general_chemistry(
    monkeypatch, api, backend, device, chemistry, dna_pdb, default_database
):
    """Default FastRelax samples attached groups and nucleic acids coherently."""
    packing = packing_driver(backend)
    if chemistry != "dna":
        pose, ctx = group_pose(FIXTURES.get(chemistry, chemistry), device)
        db = ctx.parameter_database
    else:
        kw = dict(
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        pose, db = api.pose_stack_from_file(dna_pdb, **kw), default_database
    sc = api.beta2016_score_function(device=device, param_db=db)
    groups = find_groups(pose)
    init, build, sampled = linkage_lengths(pose, groups), packing.build_rotamers, []

    def capture(*args, **kwargs):
        cur, rots = build(*args, **kwargs)
        nrots = to_numpy(rots.n_rots_for_block)
        if groups:
            assert rots.correlated_groups
        else:
            assert np.all(nrots[to_numpy(pose.block_type_ind) >= 0] > 1)
        min_rots = 1 if chemistry == "peptide_inhibitor_7zv5" else 2
        for g in groups:
            cnt = nrots[g.pose, list(g.blocks)]
            assert np.all(cnt == cnt[0]) and int(cnt[0]) >= min_rots
        sampled.append(True)
        return cur, rots

    monkeypatch.setattr(packing, "build_rotamers", capture)

    def minimize(current, sfxn, **kwargs):
        for k, v in linkage_lengths(current, groups).items():
            assert abs(v - init[k]) < 1e-4
        return api.run_cart_min(current, sfxn, optimizer_kwargs={"max_iter": 25})

    rel = api.fast_relax(pose, sc, minimizer=minimize, num_repeats=1, schedule=[1.0])
    assert len(sampled) == 1
    np.testing.assert_array_equal(
        to_numpy(rel.inter_residue_connections),
        to_numpy(pose.inter_residue_connections),
    )
    e, g = backend.score_and_grad(rel, sc)
    assert np.isfinite(e).all() and np.isfinite(g).all()
    assert all(1.1 < v < 1.8 for v in linkage_lengths(rel, groups).values())


@pytest.mark.parametrize("topology", ["free", "cycle", "external"])
@pytest.mark.parametrize("fixed_owners", [None, (2,), (0, 2), (0, 1, 2)])
def test_constrained_group_packing_preserves_geometry_and_energy(
    topology, fixed_owners, backend
):
    pose, ctx = linked_pose(topology, backend.device)
    task = None
    if fixed_owners is not None:
        task, _, _ = masked_task(pose, ctx, "packing", fixed_owners)
    packed = _pack_group(backend, pose, ctx, task)
    # Ordinary samplers may idealize bonds elsewhere; include every boundary bond/angle.
    assert_geometry(pose, packed.coords, find_groups(pose)[0].blocks)
