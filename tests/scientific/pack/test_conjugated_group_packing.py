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


@pytest.mark.parametrize("fixture", ["biotin", "free", "cycle", "external"])
def test_reused_sampler_keeps_real_pose_groups_independent(
    backend, api, device, fixture
):
    from tmol_core.pose.builder import _lockstep_group_for_block

    if fixture == "biotin":
        first, context = group_pose(FIXTURES[fixture], device)
    else:
        first, context = linked_pose(fixture, device)
    group = find_groups(first)[0]
    bt = first.block_type(0, group.anchor)
    # Distinct backbone angles expose collisions keyed only by block number.
    second = first.clone()
    n = int(second.block_coord_offset[0, group.anchor]) + bt.atom_to_idx["N"]
    coords = to_numpy(second.coords).copy()
    coords[0, n, 0] += 0.2
    second = second.replace(coords=backend.array(coords))
    db = context.parameter_database
    _, shared = group_task(first, db)

    def build(pose):
        task, sampler = group_task(pose, db, sampler=shared)
        assert sampler is shared
        return api.pack.build_rotamers(
            pose, SetPackerTask.from_packer_task(task), db.chemical
        )

    def anchor_coordinates(rotamers):
        first_rot = int(rotamers.rot_offset_for_block[0, group.anchor])
        lo = int(rotamers.coord_offset_for_rot[first_rot])
        return to_numpy(rotamers.coords[lo : lo + len(bt.atoms)])

    individual = [build(p)[1] for p in (first, second)]
    assert not np.allclose(*map(anchor_coordinates, individual))
    batch = api.PoseStackBuilder.from_poses([first, second], device=device)
    batch, rotamers = build(batch)
    ids = _lockstep_group_for_block(batch, rotamers)
    for p, reference in enumerate(individual):
        backend.assert_close(
            rotamers.n_rots_for_block[p], reference.n_rots_for_block[0]
        )
        backend.assert_close(
            rotamers.coords[rotamers.pose_ind_for_atom == p],
            reference.coords,
            rtol=2e-5,
            atol=2e-5,
        )
        assert bool((ids[p, list(group.blocks)] == p).all())


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_every_member_of_a_group_gets_the_same_rotamers(fixture, api, device):
    """Rotamer k of each member is group conformer k, so the counts must agree.

    If they diverge the correspondence is silently broken and the packer can
    pair one member's conformer with another's.
    """
    pose_stack, ctx = group_pose(FIXTURES[fixture], device)
    param_db = ctx.parameter_database
    task, _ = group_task(pose_stack, param_db)

    pose_stack, rotamer_set = api.pack.build_rotamers(
        pose_stack, SetPackerTask.from_packer_task(task), param_db.chemical
    )
    groups = find_groups(pose_stack)
    assert groups, "the fixture is supposed to have a conjugated group"

    for group in groups:
        counts = set(group_counts(rotamer_set, group))
        assert len(counts) == 1, (
            f"members of the group at anchor {group.anchor} disagree on how "
            f"many rotamers they have: {counts}"
        )
        assert counts.pop() > 1, "the group should be sampled, not frozen"


def test_distance_constraint_pairs_only_matching_group_conformers(api, backend, device):
    pose, ctx = group_pose(FIXTURES["biotin"], device)
    db = ctx.parameter_database
    task, _ = group_task(pose, db)
    task.set_chi_sample_budget(128, 64)
    pose, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), db.chemical
    )
    group = rotamers.correlated_groups[0]
    a, b = sorted(group.blocks)[:2]
    score = single_term(api, db, device, "constraint")
    (term,) = score.all_terms()
    cs = api.ConstraintSet.create_empty(n_poses=1, device=device).add_constraints(
        term.harmonic,
        backend.array([[[0, a, 0], [0, b, 0]]], np.int32),
        backend.array([[0.0, 1.0]], np.float32),
    )
    scorer = score.render_rotamer_scoring_module(
        pose.replace(constraint_set=cs), rotamers
    )
    values, (_, i, j) = backend.sparse_scores(scorer, rotamers.coords)
    n = group_counts(rotamers, group)[0]
    assert n > 1
    starts = to_numpy(rotamers.rot_offset_for_block)[0]
    np.testing.assert_array_equal(i, starts[a] + np.arange(n))
    np.testing.assert_array_equal(j, starts[b] + np.arange(n))
    xyz = to_numpy(rotamers.coords)[to_numpy(rotamers.coord_offset_for_rot)]
    np.testing.assert_allclose(values, ((xyz[i] - xyz[j]) ** 2).sum(-1), rtol=2e-6)


def test_a_group_is_sampled_as_the_product_of_its_parts(api, device):
    """The count is the anchor's library rotamers times the tree's conformers."""
    pose_stack, ctx = group_pose(FIXTURES["biotin"], device)
    param_db = ctx.parameter_database
    task, sampler = group_task(pose_stack, param_db)
    set_task = SetPackerTask.from_packer_task(task)

    # the library sampler annotates the block types when the packer runs it;
    #    asking it for chi directly means doing that first, and the per-type
    #    annotation has to precede the packed one
    pbt = pose_stack.packed_block_types
    for rt in pbt.active_block_types:
        sampler.library_sampler.annotate_residue_type(rt)
    sampler.library_sampler.annotate_packed_block_types(pbt)
    groups = find_groups(pose_stack)
    anchor_chi = sampler.anchor_library_chi(pose_stack, set_task, groups)
    enumerated = sampler.group_conformers(pose_stack, anchor_chi)
    assert enumerated, "the fixture is supposed to have a sampled group"

    for group, columns, conformers in enumerated:
        anchor_cols = [c for c in columns if c[0] == 0]
        assert anchor_cols, "the anchor's own chi belong in the product"
        n_tree = 1
        grid = conformers[:-1]
        for column, (owner, _name, _b, _c) in enumerate(columns):
            if owner != 0:
                # Budgeting may remove expansions from the residue type's
                # declared samples before constructing the retained product.
                n_tree *= np.unique(grid[:, column]).size
        # the grid is a product of the per-chi sample counts, plus the one
        #    conformer the group came in with
        assert grid.shape[0] % n_tree == 0
        assert conformers.shape[1] == len(columns)
        assert conformers.shape[0] * len(group.blocks) <= max(
            sampler.chi_sample_expanded_limit, sampler.chi_sample_limit
        )
        # An explicit task budget must survive conversion without changing
        # the sampler the caller may reuse for another pose/task.
        task.set_chi_sample_budget(1, 1)
        restricted = SetPackerTask.from_packer_task(task)
        assert restricted.chi_sample_budget == (1, 1)
        with pytest.raises(ValueError, match="Sampling budget"):
            sampler.group_conformers(
                pose_stack, anchor_chi, restricted.chi_sample_budget
            )
        assert sampler.chi_sample_limit == 1000


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_bond_survives_packing(fixture, api, device):
    """Every bond joining a group's blocks keeps its length through a pack."""
    pose_stack, ctx = group_pose(FIXTURES[fixture], device)
    param_db = ctx.parameter_database
    sfxn = api.beta2016_score_function(device=device, param_db=param_db)

    groups = find_groups(pose_stack)
    before = linkage_lengths(pose_stack, groups)

    task, _ = group_task(pose_stack, param_db)
    packed = api.pack_rotamers(pose_stack, sfxn, task, verbose=False)
    after = linkage_lengths(packed, groups)

    for key, length in before.items():
        assert after[key] == pytest.approx(length, abs=1e-2), (
            f"the bond between blocks {key} went from {length:.3f} to "
            f"{after[key]:.3f} A during packing"
        )


def _pack_group(backend, pose, context, task=None):
    database = context.parameter_database
    score = backend.api().beta2016_score_function(device=pose.device, param_db=database)
    grouped = task is None
    if grouped:
        task, _ = group_task(pose, database)
    return pack_and_check_score(backend, pose, score, task, grouped=grouped)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_packers_energy_matches_what_the_pose_scores(fixture, backend):
    """Folding a group onto one representative must count each pair once."""
    pose, context = group_pose(FIXTURES[fixture], backend.device)
    _pack_group(backend, pose, context)


@pytest.mark.parametrize("chemistry", ["biotin", "dna", "peptide_inhibitor_7zv5"])
def test_default_relax_samples_general_chemistry(
    monkeypatch, api, backend, device, chemistry, dna_pdb, default_database
):
    """Default FastRelax samples attached groups and nucleic acids coherently."""
    packing = packing_driver(backend)

    if chemistry != "dna":
        pose, context = group_pose(FIXTURES.get(chemistry, chemistry), device)
        database = context.parameter_database
    else:
        pose = api.pose_stack_from_file(
            dna_pdb,
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        database = default_database
    score = api.beta2016_score_function(device=device, param_db=database)
    groups = find_groups(pose)
    initial = linkage_lengths(pose, groups)
    build = packing.build_rotamers
    sampled = []

    def capture(*args, **kwargs):
        current, rotamers = build(*args, **kwargs)
        if groups:
            assert rotamers.correlated_groups
        else:
            assert np.all(
                to_numpy(rotamers.n_rots_for_block)[to_numpy(pose.block_type_ind) >= 0]
                > 1
            )
        for group in groups:
            counts = to_numpy(rotamers.n_rots_for_block)[group.pose, list(group.blocks)]
            assert np.all(counts == counts[0])
            assert int(counts[0]) >= (1 if chemistry == "peptide_inhibitor_7zv5" else 2)
        sampled.append(True)
        return current, rotamers

    monkeypatch.setattr(packing, "build_rotamers", capture)

    def minimize(current, sfxn, **kwargs):
        for link, length in linkage_lengths(current, groups).items():
            assert abs(length - initial[link]) < 1e-4
        return api.run_cart_min(current, sfxn, optimizer_kwargs={"max_iter": 25})

    relaxed = api.fast_relax(
        pose,
        score,
        minimizer=minimize,
        num_repeats=1,
        schedule=[1.0],
    )
    assert len(sampled) == 1
    np.testing.assert_array_equal(
        to_numpy(relaxed.inter_residue_connections),
        to_numpy(pose.inter_residue_connections),
    )
    energy, gradient = backend.score_and_grad(relaxed, score)
    assert np.isfinite(energy).all() and np.isfinite(gradient).all()
    for length in linkage_lengths(relaxed, groups).values():
        assert 1.1 < length < 1.8


@pytest.mark.parametrize("topology", ["free", "cycle", "external"])
@pytest.mark.parametrize("fixed_owners", [None, (2,), (0, 2), (0, 1, 2)])
def test_constrained_group_packing_preserves_geometry_and_energy(
    topology, fixed_owners, backend
):
    pose, context = linked_pose(topology, backend.device)
    task = None
    if fixed_owners is not None:
        task, _, _ = masked_task(pose, context, "packing", fixed_owners)
    packed = _pack_group(backend, pose, context, task)
    # Ordinary samplers may idealize bonds elsewhere. Include every boundary
    # bond and angle in the comparison to the input.
    assert_geometry(pose, packed.coords, find_groups(pose)[0].blocks)
