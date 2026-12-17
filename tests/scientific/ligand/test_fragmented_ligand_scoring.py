"""Validate user-defined ligand fragments through each public frontend."""

from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest

from tests.scientific.ligand.fragments import (
    annotate_at_bridge,
    annotate_at_cuts,
    build_complex,
    build_fragmented,
    load_fixture,
)
from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tests.scientific.pose import block_type_names
from tmol_core.io.split_block_mapping import SplitBlockMapping
from tmol_core.ligand import FRAGMENT_ID_ANNOTATION, LigandPreparationError
from tmol_core.ligand.fragment_imposition import unsplit_pose_stack
from tmol_core.runtime import to_numpy


def test_fragment_definition_connections_icoors_and_mapping(device):
    pose, _, mapping = build_fragmented(device)

    blocks = sorted(e.block_ind for e in mapping.entries if e.pose_ind == 0)
    a, b = blocks
    types = pose.packed_block_types.active_block_types
    fragments = [types[int(pose.block_type_ind[0, i])] for i in blocks]
    assert sorted(bt.name for bt in fragments) == ["LG1.1", "LG1.2"]
    connections = to_numpy(pose.inter_residue_connections[0])
    for block, partner, block_type in zip(blocks, (b, a), fragments):
        assert np.flatnonzero(connections[block, :, 0] == partner).tolist() == [0]
        assert tuple(connections[block, 0]) == (partner, 0)
        assert block_type.connections[0].name.startswith("conn_")
        connection_names = {connection.name for connection in block_type.connections}
        icoor_names = {icoor.name for icoor in block_type.icoors}
        assert block_type.is_ligand_fragment
        assert not block_type.hydrogens_regenerated
        assert connection_names <= icoor_names


def test_fragmentation_uses_ligand_already_in_parameter_database(api, device):
    structure, params_path, preparation = load_fixture()
    _, whole_context, _ = build_complex(structure, params_path, device)
    annotated = annotate_at_bridge(structure, preparation)

    pose = api.pose_stack_from_atom_array(
        annotated,
        device=device,
        param_db=whole_context.parameter_database,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )

    pbt = pose.packed_block_types
    frag_names = sorted(
        pbt.active_block_types[int(pose.block_type_ind[e.pose_ind, e.block_ind])].name
        for e in pose.split_block_mapping.entries
        if e.pose_ind == 0
    )
    assert frag_names == ["LG1.1", "LG1.2"]


def test_fragment_interactions_validate_inputs(api, backend, device):
    pose, _, mapping = build_fragmented(device)

    with pytest.raises(TypeError, match="boolean"):
        api.calculate_fragment_interactions(
            pose,
            backend.xp.zeros_like(pose.block_type_ind),
            sfxn=None,
        )

    partner_mask = to_numpy(pose.block_type_ind) >= 0
    for entry in mapping.entries:
        partner_mask[entry.pose_ind, entry.block_ind] = False
    with pytest.raises(ValueError, match="sfxn is required"):
        api.calculate_fragment_interactions(
            pose,
            backend.array(partner_mask),
            sfxn=None,
        )


def test_duplicate_ligand_names_require_same_fragment_layout(api):
    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    ligand = annotated[annotated.res_name == LIGAND_RES_NAME]
    duplicate = ligand.copy()
    duplicate.res_id[:] = ligand.res_id[0] + 1
    duplicate.tmol_fragment_id[:] = 3 - duplicate.tmol_fragment_id

    with pytest.raises(LigandPreparationError, match="same name"):
        api.ligand.prepare_ligands(
            ligand + duplicate,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


def test_prepare_ligands_rejects_too_small_fragment(api):
    structure, params_path, _ = load_fixture("egfr")
    annotated = structure.copy()
    ligand_mask = annotated.res_name == LIGAND_RES_NAME
    fragment_ids = np.zeros(annotated.array_length(), dtype=np.int32)
    fragment_ids[ligand_mask] = 2
    fragment_ids[ligand_mask & np.isin(annotated.atom_name, ["C1", "C2", "H1"])] = 1
    annotated.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)

    with pytest.raises(
        LigandPreparationError,
        match=f"invalid {FRAGMENT_ID_ANNOTATION} annotation.*at least 3 heavy atoms",
    ):
        api.ligand.prepare_ligands(
            annotated,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


def test_prepare_ligands_rejects_unassigned_fragment_atoms_public_path(api):
    structure, params_path, _ = load_fixture("egfr")
    annotated = structure.copy()
    ligand_mask = annotated.res_name == LIGAND_RES_NAME
    fragment_ids = np.zeros(annotated.array_length(), dtype=np.int32)
    fragment_ids[ligand_mask] = 1
    fragment_ids[ligand_mask & np.isin(annotated.atom_name, ["C1", "C2", "C3"])] = 2
    fragment_ids[ligand_mask & (annotated.atom_name == "H1")] = 0
    annotated.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)

    with pytest.raises(
        LigandPreparationError,
        match=f"invalid {FRAGMENT_ID_ANNOTATION} annotation.*positive",
    ):
        api.ligand.prepare_ligands(
            annotated,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


@pytest.fixture
def fragment_stack(api, device):
    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    _, context, _ = build_complex(annotated, params_path, device)
    stack = struc.stack([annotated, annotated])
    return api.pose_stack_from_atom_array(
        stack,
        device=device,
        context=context,
        optimize_hydrogens=False,
    )


def test_fragment_mapping_is_stable_for_atom_array_stack(fragment_stack):
    pose = fragment_stack
    mapping = pose.split_block_mapping
    assert pose.n_poses == 2
    assert len(mapping.entries) == 4  # 2 poses × 2 fragments
    # Each distinct fragment block index appears in both poses
    pose0_block_inds = {e.block_ind for e in mapping.entries if e.pose_ind == 0}
    assert len(pose0_block_inds) == 2
    for block_ind in pose0_block_inds:
        assert {e.pose_ind for e in mapping.entries if e.block_ind == block_ind} == {
            0,
            1,
        }
    assert pose.clone().split_block_mapping is mapping
    split_mapping = pose.split(1).split_block_mapping
    assert len(split_mapping.entries) == 2
    assert {e.pose_ind for e in split_mapping.entries} == {0}
    assert len({e.block_ind for e in split_mapping.entries}) == 2


def test_fragmented_ligand_export_restores_original_residue(backend, api, device):
    import attr

    pose, context, mapping = build_fragmented(device)
    pose = attr.evolve(pose, coords=backend.array(to_numpy(pose.coords).copy()))
    assert pose.split_block_mapping is mapping

    split = api.atom_array_from_pose_stack(
        pose, context.canonical_ordering, merge_fragments=False
    )
    restored = api.recombine_fragmented_ligands(split, pose)
    merged = api.atom_array_from_pose_stack(pose, context.canonical_ordering)

    np.testing.assert_array_equal(merged.res_name, restored.res_name)
    np.testing.assert_array_equal(merged.res_id, restored.res_id)
    assert not np.any(np.char.startswith(merged.res_name, f"{LIGAND_RES_NAME}."))
    pbt = pose.packed_block_types
    expected_frag_res_ids = {
        (
            int(pose.pdb_info.residue_labels[e.pose_ind, e.block_ind]),
            pbt.active_block_types[
                int(pose.block_type_ind[e.pose_ind, e.block_ind])
            ].name,
        )
        for e in mapping.entries
        if e.pose_ind == 0
    }
    assert {
        (int(res_id), str(res_name))
        for res_id, res_name in zip(split.res_id, split.res_name)
        if str(res_name).startswith(f"{LIGAND_RES_NAME}.")
    } == expected_frag_res_ids

    if backend.framework == "torch":
        from tmol.io._canonical import _atom_records_from_pose_stack as records
    else:
        records = api.io.atom_records_from_pose_stack

    split_ids = {row["resi"] for row in records(pose, merge_fragments=False)}
    merged_ids = {row["resi"] for row in records(pose)}
    assert {label for label, _ in expected_frag_res_ids} <= split_ids
    assert {label for label, _ in expected_frag_res_ids}.isdisjoint(merged_ids)
    assert {
        e.orig_residue_label for e in mapping.entries if e.pose_ind == 0
    } <= merged_ids


def test_fragmented_ligand_preserves_atom37_routing(api, backend, device):
    from tests.scientific.io.atom37 import atomized_atom37

    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    _, context, _ = build_complex(annotated, params_path, device)
    atoms, xyz = atomized_atom37(annotated)

    def construct(builder=None, *, optimize=False):
        return backend.atom37_pose(
            backend.array(xyz.copy()),
            atoms,
            context,
            builder=builder,
            optimize=optimize,
        )

    pose, pullback = construct(optimize=True)
    assert len(pose.split_block_mapping.entries) == 2
    assert bool(backend.xp.isfinite(pose.coords[pose.real_atoms]).all())
    assert np.count_nonzero(pullback()) > 0

    builder = api.io.prepare_atom37_pose_builder(atoms, context)
    prepared, pullback = construct(builder)
    assert len(prepared.split_block_mapping.entries) == 2
    assert np.count_nonzero(pullback()) > 0

    xyz[:, :, 1, 0] += 0.25
    expected, _ = construct()
    actual, _ = construct(builder)
    backend.assert_close(actual.coords, expected.coords, rtol=1.3e-6, atol=1e-5)


def test_pose_stack_builder_preserves_fragment_mapping(api, backend, device):
    pose, context, mapping = build_fragmented(device)
    # An unindexed CUDA request must resolve to the concrete tensor device.
    builder_device = (
        backend.module.device(device.type) if backend.framework == "torch" else device
    )
    batched = api.PoseStackBuilder.from_poses([pose, pose], device=builder_device)
    assert batched.device == batched.coords.device
    batched_mapping = batched.split_block_mapping
    assert batched_mapping is not None
    assert len(batched_mapping.entries) == 2 * len(mapping.entries)
    assert {entry.pose_ind for entry in batched_mapping.entries} == {0, 1}
    source_orig_names = {
        pose.packed_block_types.active_block_types[entry.orig_block_type_ind].name
        for entry in mapping.entries
    }
    combined_orig_names = {
        batched.packed_block_types.active_block_types[entry.orig_block_type_ind].name
        for entry in batched_mapping.entries
    }
    assert combined_orig_names == source_orig_names

    partners = to_numpy(batched.block_type_ind) >= 0
    for entry in batched_mapping.entries:
        partners[entry.pose_ind, entry.block_ind] = False
    sfxn = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    interactions = api.calculate_fragment_interactions(
        batched, backend.array(partners.copy()), sfxn=sfxn, sum_terms=False
    ).scores
    backend.assert_close(interactions[:, 0], interactions[:, 1], rtol=1.3e-6, atol=1e-5)

    first = batched_mapping.entries[0]
    partners[first.pose_ind, first.block_ind] = True
    with pytest.raises(ValueError, match="must not include ligand fragment"):
        api.calculate_fragment_interactions(batched, backend.array(partners), sfxn=sfxn)


@pytest.mark.parametrize(
    ("target", "fragmentation"),
    [
        ("ace", "bridge"),
        ("cox1", "bridge"),
        ("hsp90", "bridge"),
        ("ace", "multi"),
    ],
)
def test_fragmented_ligand_ddg_and_total_pose_parity(
    target, fragmentation, api, backend, device
):
    structure, params_path, preparation = load_fixture(target)
    if fragmentation == "bridge":
        annotated = annotate_at_bridge(structure, preparation)
    else:
        cuts = (
            ("C1", "C2"),
            ("C3", "C4"),
            ("C5", "C9"),
            ("C11", "C12"),
            ("C15", "C16"),
        )
        annotated = annotate_at_cuts(structure, preparation, cuts)

    whole, original, _ = build_complex(structure, params_path, device)
    split, context, mapping = build_complex(annotated, params_path, device)
    entries = [e for e in mapping.entries if e.pose_ind == 0]
    if fragmentation == "multi":
        assert len(entries) >= 3
        heavy = {
            a.name
            for a in preparation.residue_type.atoms
            if not a.atom_type.upper().startswith("H")
        }
        assert (
            min(
                sum(a.name in heavy for a in split.block_type(0, e.block_ind).atoms)
                for e in entries
            )
            == 3
        )

    whole_mask = np.array(block_type_names(whole)) == LIGAND_RES_NAME
    split_mask = np.zeros(split.max_n_blocks, bool)
    split_mask[[e.block_ind for e in entries]] = True

    def evaluate(pose, db, ligand):
        score = api.beta2016_score_function(device=device, param_db=db)
        partner = ~ligand & (to_numpy(pose.block_type_ind[0]) >= 0)
        ddg = backend.interface_scores(pose, score, ligand, partner)
        return score, partner, ddg

    whole_score, _, whole_ddg = evaluate(whole, original.parameter_database, whole_mask)
    split_score, partners, split_ddg = evaluate(
        split, context.parameter_database, split_mask
    )
    attributed = api.calculate_fragment_interactions(
        split,
        backend.array(partners[None]),
        mapping=mapping,
        sfxn=split_score,
        sum_terms=False,
    ).scores.sum(2)

    # Fragmentation changes the accumulation order, particularly for multiple cuts.
    def compare(actual, expected):
        backend.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    compare(split_ddg, whole_ddg)
    backend.assert_close(attributed, split_ddg, rtol=1e-5, atol=1e-5)
    compare(attributed, whole_ddg)
    compare(split_ddg.sum(0), whole_ddg.sum(0))

    def energy(pose, score, weighted):
        return score.render_whole_pose_scoring_module(pose)(
            pose.coords, sum_terms=weighted, apply_weights=weighted
        )

    for weighted in (False, True):
        compare(
            energy(split, split_score, weighted), energy(whole, whole_score, weighted)
        )

    if target == "ace" and fragmentation == "bridge":
        _, whole_grad = backend.score_and_grad(whole, whole_score)
        _, split_grad = backend.score_and_grad(split, split_score)
        assert np.isfinite(whole_grad).all()
        assert np.isfinite(split_grad).all()
        # Fragments can reorder the ligand, so compare every atom by name.
        ligand = int(np.flatnonzero(whole_mask)[0])
        offset = int(whole.block_coord_offset[0, ligand])
        indices = whole.block_type(0, ligand).atom_to_idx
        for e in entries:
            atoms = split.block_type(0, e.block_ind).atoms
            start = int(split.block_coord_offset[0, e.block_ind])
            np.testing.assert_allclose(
                split_grad[0, start : start + len(atoms)],
                whole_grad[0, [offset + indices[a.name] for a in atoms]],
                rtol=1e-3,
                atol=1e-3,
                strict=True,
                equal_nan=False,
            )


@pytest.fixture
def reconstruction(backend, device):
    """Build the intermediate layout independently of the final pose constructor."""
    from tmol_core.array import exclusive_cumsum

    if backend.framework == "torch":
        from tmol.ligand import _fragmentation as ops
    else:
        from tmol_core.ligand import fragment_reconstruction as ops

    pose, _, mapping = build_fragmented(device)
    pbt = pose.packed_block_types
    groups, split, lookup = ops._unsplit_group_entries(mapping)
    rows = ops._unsplit_per_pose_blocks(pose, split, lookup)
    old_to_new = ops._unsplit_old_to_new(rows, pose, split, lookup)
    shape = (len(pose), max(map(len, rows)))
    counts = np.zeros(shape, np.int32)
    sizes = to_numpy(pbt.n_atoms)
    for p, row in enumerate(rows):
        counts[p, : len(row)] = [sizes[kind] for kind, _, _ in row]
    offsets = exclusive_cumsum(backend.array(counts))
    capacity = int(counts.sum(axis=1).max())
    coords, starts = ops._unsplit_build_coords(
        rows, pbt, groups, pose, offsets, capacity, len(pose)
    )
    connections = ops._unsplit_connections(
        pose, pbt, *shape, split, lookup, old_to_new, device
    )
    chains, info = ops._unsplit_chain_and_pdb(
        pose, old_to_new, pbt, rows, starts, *shape, capacity, device
    )
    return SimpleNamespace(
        pose=pose,
        rows=rows,
        groups=groups,
        remap=old_to_new,
        shape=shape,
        coords=coords,
        offsets=starts,
        connections=to_numpy(connections),
        chains=to_numpy(chains),
        info=info,
    )


def test_unsplit_build_coords_fragment_atoms_at_original_positions(reconstruction):
    """Every fragment atom goes back to its original ligand slot."""
    r = reconstruction
    coords, starts = map(to_numpy, (r.pose.coords, r.pose.block_coord_offset))
    for p, row in enumerate(r.rows):
        for b, (_, kind, source) in enumerate(row):
            if kind == "group":
                for entry in r.groups[source]:
                    old = starts[p, entry.block_ind]
                    indices = np.asarray(entry.split_to_orig_atom_inds)
                    np.testing.assert_array_equal(
                        r.coords[p, r.offsets[p, b] + indices],
                        coords[p, old : old + len(indices)],
                    )


def test_unsplit_build_coords_non_fragment_blocks_unchanged(reconstruction):
    r = reconstruction
    coords, starts = map(to_numpy, (r.pose.coords, r.pose.block_coord_offset))
    sizes = to_numpy(r.pose.packed_block_types.n_atoms)
    for p, row in enumerate(r.rows):
        for b, (t, kind, source) in enumerate(row):
            if kind == "orig":
                old, new = starts[p, source], r.offsets[p, b]
                np.testing.assert_array_equal(
                    r.coords[p, new : new + sizes[t]], coords[p, old : old + sizes[t]]
                )


def test_unsplit_connections_intra_fragment_bond_removed(reconstruction):
    r = reconstruction
    first = min(
        e.block_ind for e in r.pose.split_block_mapping.entries if e.pose_ind == 0
    )
    ligand = r.remap[0][first]
    assert ligand >= 0
    # The ACE ligand has no external bonds.
    assert (r.connections[0, ligand, :, 0] == -1).all()


def test_unsplit_connections_non_fragment_block_connections_preserved(reconstruction):
    r = reconstruction
    split = {(e.pose_ind, e.block_ind) for e in r.pose.split_block_mapping.entries}
    old_connections = to_numpy(r.pose.inter_residue_connections)
    for p, mapping in enumerate(r.remap):
        for old, new in mapping.items():
            if new < 0 or (p, old) in split:
                continue
            n = len(r.pose.block_type(p, old).connections)
            partners = old_connections[p, old, :n, 0]
            np.testing.assert_array_equal(
                r.connections[p, new, :n, 0],
                [mapping.get(partner, -1) for partner in partners],
            )


def test_unsplit_chain_and_pdb_shape_and_metadata(reconstruction):
    r = reconstruction
    assert r.chains.shape == r.info.residue_labels.shape == r.shape
    chains = to_numpy(r.pose.chain_id)
    for p, mapping in enumerate(r.remap):
        for old, new in mapping.items():
            if new >= 0:
                assert chains[p, old] == r.chains[p, new]
                assert (
                    r.pose.pdb_info.residue_labels[p, old]
                    == r.info.residue_labels[p, new]
                )


def test_unsplit_pose_stack_no_split_mapping_is_noop(device):
    """With no split_block_mapping, unsplit_pose_stack is a near-identity."""
    structure, params_path, _ = load_fixture()
    pose, _, _ = build_complex(structure, params_path, device)
    assert pose.split_block_mapping is None
    result = unsplit_pose_stack(pose)
    assert result.split_block_mapping is None
    assert result.n_poses == pose.n_poses


def test_unsplit_pose_stack_block_count_decreases_by_one(device):
    """Two fragment blocks collapse into one original block, reducing the count by 1."""
    pose, _, _ = build_fragmented(device)
    n_before = np.count_nonzero(to_numpy(pose.block_type_ind) >= 0)
    result = unsplit_pose_stack(pose)
    n_after = np.count_nonzero(to_numpy(result.block_type_ind) >= 0)
    assert n_after == n_before - 1


def test_unsplit_pose_stack_original_block_type_restored(device):
    """The original ligand type (LG1) is present; fragment types (LG1.1, LG1.2) are gone."""
    pose, _, _ = build_fragmented(device)
    result = unsplit_pose_stack(pose)
    names = block_type_names(result)
    assert LIGAND_RES_NAME in names
    assert f"{LIGAND_RES_NAME}.1" not in names
    assert f"{LIGAND_RES_NAME}.2" not in names


def test_unsplit_pose_stack_clears_split_block_mapping(device):
    """The result always has split_block_mapping=None."""
    pose, _, _ = build_fragmented(device)
    result = unsplit_pose_stack(pose)
    assert result.split_block_mapping is None


def test_unsplit_pose_stack_fragment_atom_coords_preserved(device):
    """Every atom in the unsplit ligand block carries coordinates from its fragment."""
    pose, _, _ = build_fragmented(device)
    result = unsplit_pose_stack(pose)

    ligand = block_type_names(result).index(LIGAND_RES_NAME)
    offset = int(result.block_coord_offset[0, ligand])
    restored, split = to_numpy(result.coords[0]), to_numpy(pose.coords[0])
    for entry in pose.split_block_mapping.entries:
        if entry.pose_ind != 0:
            continue
        block = entry.block_ind
        start = int(pose.block_coord_offset[0, block])
        count = len(
            pose.packed_block_types.active_block_types[
                int(pose.block_type_ind[0, block])
            ].atoms
        )
        assert len(entry.split_to_orig_atom_inds) == count
        np.testing.assert_allclose(
            restored[offset + entry.split_to_orig_atom_inds],
            split[start : start + count],
            rtol=1e-5,
            atol=1e-5,
            equal_nan=False,
            strict=True,
        )


def test_unsplit_pose_stack_two_pose_stack(fragment_stack):
    assert len(fragment_stack) == 2
    result = unsplit_pose_stack(fragment_stack)
    assert len(result) == 2
    assert result.split_block_mapping is None
    for p in range(2):
        assert LIGAND_RES_NAME in block_type_names(result, p)


def _legacy_mapping(*records):
    return SimpleNamespace(
        blocks=tuple(
            SimpleNamespace(pose_index=p, block_index=b, pose_residue_label=r)
            for p, b, r in records
        )
    )


@pytest.fixture
def fragment_pose(backend):
    return SimpleNamespace(
        n_poses=2,
        max_n_blocks=4,
        block_type_ind=backend.array(np.zeros((2, 4), np.int32)),
        device=backend.device,
    )


def test_fragment_mapping_normalizes_legacy_records(
    backend, fragment_pose, ubiquitin, api, device
):
    mapping = _legacy_mapping((0, 3, 8), (0, 1, 7), (1, 3, 8), (1, 1, 7))
    expected = [3, 1, 7, 5]
    if backend.framework == "torch":
        from tmol.score._fragment_interactions import _fragment_mapping_data

        data = _fragment_mapping_data(fragment_pose, mapping)
        assert _fragment_mapping_data(fragment_pose, mapping) is data
        backend.assert_close(
            data.record_linear_indices, backend.array(expected, np.int64)
        )
        records = data.fragment_records
    else:
        from tmol_core.scoring.fragment_interactions import fragment_mapping_plan

        assert fragment_mapping_plan(mapping, 2, 4).record_linear_indices == tuple(
            expected
        )
        pose = api.PoseStackBuilder.from_poses([ubiquitin(4)] * 2, device=device)
        scorer = api.render_fragment_interactions(
            pose,
            backend.array([[True, False, True, False]] * 2),
            api.beta2016_score_function(device=device),
            mapping=mapping,
        )
        backend.assert_close(scorer.indices, backend.array([1, 3], np.int32))
        records = scorer.mapping
    assert [record.block_index for record in records] == [1, 3]


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        (SplitBlockMapping(entries=()), "no entries for pose 0"),
        (
            _legacy_mapping((0, 1, 7), (1, 2, 7)),
            "identical block topology",
        ),
        (
            _legacy_mapping((0, 4, 7), (1, 4, 7)),
            "outside the pose stack",
        ),
        (
            _legacy_mapping((0, 1, 7), (0, 1, 7), (1, 1, 7)),
            "duplicate columns",
        ),
    ],
)
def test_fragment_mapping_rejects_invalid_topology(
    api, backend, fragment_pose, mapping, message
):
    with pytest.raises(ValueError, match=message):
        api.calculate_fragment_interactions(
            fragment_pose,
            backend.array(np.zeros((2, 4), bool)),
            sfxn=object(),
            mapping=mapping,
        )


def _fragment_reducer(backend, partner_mask, count, **options):
    if backend.framework == "torch":
        from tmol.score._fragment_interactions import _sum_fragment_partner_scores

        fragments = backend.module.arange(count, device=backend.device)
        return lambda scores: _sum_fragment_partner_scores(
            scores, partner_mask, fragments, **options
        )

    from tmol_jax.score.fragment_interactions import _fragment_values

    # JAX consumes a list of block pairs. Enumerate the dense fixture once,
    # including both directions and the diagonal, outside the timed reduction.
    poses, blocks = partner_mask.shape
    pairs = backend.array(np.indices((poses, blocks, blocks), np.int32).reshape(3, -1))
    cols = np.arange(blocks, dtype=np.int32)
    cols[count:] = -1
    columns = backend.array(cols)
    return lambda scores: _fragment_values(
        scores.reshape(scores.shape[0], -1),
        pairs,
        columns,
        partner_mask,
        n_fragments=count,
        sum_terms=False,
    )


def _fragment_inputs(backend, shape, cutoff):
    if backend.framework == "torch":
        torch = backend.module
        options = dict(
            device=backend.device,
            generator=torch.Generator(device=backend.device).manual_seed(17),
        )
        return torch.randn(shape, **options), torch.rand(shape[1:3], **options) > cutoff
    rng = np.random.default_rng(17)
    return backend.array(rng.standard_normal(shape, dtype=np.float32)), backend.array(
        rng.random(shape[1:3]) > cutoff
    )


@pytest.mark.parametrize("n_fragments", [1, 5])
def test_fragment_partner_reduction_matches_loop(backend, n_fragments):
    scores, mask = _fragment_inputs(backend, (3, 2, 9, 9), 0.3)
    # Force Torch to process at most two fragments at a time.
    bytes_per_fragment = 2 * 3 * 2 * 9 * scores.itemsize
    reduce = _fragment_reducer(
        backend, mask, n_fragments, max_workspace_bytes=2 * bytes_per_fragment
    )

    def reference(values):
        return backend.xp.stack(
            [
                (values[:, :, i, :] * mask[None]).sum(2)
                + (values[:, :, :, i] * mask[None]).sum(2)
                for i in range(n_fragments)
            ],
            axis=2,
        )

    if backend.framework == "torch":
        torch = backend.module
        scores.requires_grad_()
        expected = reference(scores)
        actual = reduce(scores)
        torch.testing.assert_close(actual, expected)
        expected_grad = torch.autograd.grad(expected.sum(), scores, retain_graph=True)[
            0
        ]
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), scores)[0], expected_grad
        )
    else:
        expected, expected_grad = backend.scorer_value_and_grad(reference, scores)
        actual, gradient = backend.scorer_value_and_grad(reduce, scores)
        np.testing.assert_allclose(
            actual, expected, rtol=1.3e-6, atol=1e-5, strict=True, equal_nan=False
        )
        np.testing.assert_array_equal(gradient, expected_grad, strict=True)


def test_fragment_partner_reduction_accepts_no_fragments(backend):
    scores = backend.array(np.zeros((3, 2, 9, 9), np.float32))
    reduce = _fragment_reducer(backend, backend.array(np.zeros((2, 9), bool)), 0)
    if backend.framework == "torch":
        scores.requires_grad_()
    result = reduce(scores)
    assert result.shape == (3, 2, 0)
    assert result.dtype == scores.dtype
    assert result.device == scores.device
    if backend.framework == "torch":
        assert result.requires_grad
    _, gradient = backend.scorer_value_and_grad(reduce, scores)
    assert not np.count_nonzero(gradient)


@pytest.mark.benchmark(group="fragment_partner_reduction")
def test_fragment_partner_reduction_benchmark(benchmark, backend):
    scores, mask = _fragment_inputs(backend, (22, 8, 100, 100), 0.2)
    reduce = _fragment_reducer(backend, mask, 7)

    def run():
        result = reduce(scores)
        backend.synchronize(result)
        return result

    run()
    assert benchmark(run).shape == (22, 8, 7)


def test_fragment_cut_at_linear_centre_preserves_torsions(
    tmp_path, api, backend, device
):
    """Split 4-octyne across the triple bond and across either adjacent bond."""
    from tests.scientific.score import single_term

    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "CCCC#CCCC", res_name=LIGAND_RES_NAME, protonate=False, seed=1
    )
    prep = api.ligand.prepare_single_ligand(info)
    path = tmp_path / "octyne.tmol"
    api.ligand.write_params_file(prep, path)
    structure = info.atom_array[info.atom_array.element != "H"]
    structure.chain_id[:] = "A"
    whole, ctx, _ = build_complex(structure, path, device)
    source = whole.packed_block_types.active_block_types[
        int(whole.block_type_ind[0, 0])
    ]

    def evaluate(pose, context, order):
        sfxn = single_term(api, context.parameter_database, device, "genbonded")
        scorer = sfxn.render_whole_pose_scoring_module(pose)
        # Differentiate the gather so the gradient stays in source atom order.
        with backend.double_precision():
            coords = backend.array(to_numpy(whole.coords), np.float64)
            return backend.scorer_value_and_grad(lambda x: scorer(x[:, order]), coords)

    expected = evaluate(whole, ctx, slice(None))
    assert np.linalg.norm(expected[1]) > 0
    for cut in [("C3", "C4"), ("C4", "C5"), ("C5", "C6")]:
        annotated = annotate_at_cuts(structure, prep, [cut])
        pose, context, mapping = build_complex(annotated, path, device)
        assert len(mapping.entries) == 2
        order = [
            source.atom_to_idx[atom.name]
            for idx in pose.block_type_ind[0].tolist()
            for atom in pose.packed_block_types.active_block_types[idx].atoms
        ]
        actual = evaluate(pose, context, backend.array(order))
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(
                value, reference, rtol=1e-6, atol=1e-6, equal_nan=False
            )
