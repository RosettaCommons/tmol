"""Validate user-defined ligand fragments through each public frontend."""

from types import SimpleNamespace

import attr
import biotite.structure as struc
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.scientific.io.atom37 import atomized_atom37
from tests.scientific.ligand.fragments import (
    annotate_at_bridge,
    annotate_at_cuts,
    build_complex,
    build_fragmented,
    load_fixture,
)
from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tests.scientific.pose import block_type_names
from tests.scientific.score import single_term
from tmol_core.io.split_block_mapping import SplitBlockMapping
from tmol_core.ligand import FRAGMENT_ID_ANNOTATION, LigandPreparationError
from tmol_core.ligand.fragment_imposition import unsplit_pose_stack
from tmol_core.runtime import to_numpy


def _partner_mask(pose, mapping):
    mask = to_numpy(pose.block_type_ind) >= 0
    for e in mapping.entries:
        mask[e.pose_ind, e.block_ind] = False
    return mask


def _legacy_mapping(*records):
    return SimpleNamespace(
        blocks=tuple(
            SimpleNamespace(pose_index=p, block_index=b, pose_residue_label=r)
            for p, b, r in records
        )
    )


def _pose0_entries(mapping):
    return [e for e in mapping.entries if e.pose_ind == 0]


def _bt(pose, p, b):
    return pose.packed_block_types.active_block_types[int(pose.block_type_ind[p, b])]


def _prepare_frags(api, atoms, path):
    return api.ligand.prepare_ligands(
        atoms, params_files=[str(path)], return_fragment_definitions=True
    )


def _strict_close(actual, expected, *, rtol=1e-5, atol=1e-5):
    assert_allclose(
        actual, expected, rtol=rtol, atol=atol, strict=True, equal_nan=False
    )


def _unsplit(device):
    pose, _, _ = build_fragmented(device)
    return pose, unsplit_pose_stack(pose)


@pytest.fixture
def fragment_stack(api, device):
    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    _, context, _ = build_complex(annotated, params_path, device)
    return api.pose_stack_from_atom_array(
        struc.stack([annotated, annotated]),
        device=device,
        context=context,
        optimize_hydrogens=False,
    )


@pytest.fixture
def fragment_pose(backend):
    return SimpleNamespace(
        n_poses=2,
        max_n_blocks=4,
        block_type_ind=backend.array(np.zeros((2, 4), np.int32)),
        device=backend.device,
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


def test_fragment_definition_connections_icoors_and_mapping(device):
    pose, _, mapping = build_fragmented(device)
    blocks = sorted(e.block_ind for e in _pose0_entries(mapping))
    a, b = blocks
    frags = [_bt(pose, 0, i) for i in blocks]
    assert sorted(bt.name for bt in frags) == ["LG1.1", "LG1.2"]
    conns = to_numpy(pose.inter_residue_connections[0])
    for blk, partner, bt in zip(blocks, (b, a), frags):
        assert np.flatnonzero(conns[blk, :, 0] == partner).tolist() == [0]
        assert tuple(conns[blk, 0]) == (partner, 0)
        assert bt.connections[0].name.startswith("conn_")
        assert bt.is_ligand_fragment and not bt.hydrogens_regenerated
        assert {c.name for c in bt.connections} <= {ic.name for ic in bt.icoors}


def test_fragmentation_uses_ligand_already_in_parameter_database(api, device):
    struct, path, prep = load_fixture()
    _, whole_ctx, _ = build_complex(struct, path, device)
    pose = api.pose_stack_from_atom_array(
        annotate_at_bridge(struct, prep),
        device=device,
        param_db=whole_ctx.parameter_database,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    assert sorted(
        _bt(pose, e.pose_ind, e.block_ind).name
        for e in _pose0_entries(pose.split_block_mapping)
    ) == ["LG1.1", "LG1.2"]


def test_fragment_interactions_validate_inputs(api, backend, device):
    pose, _, mapping = build_fragmented(device)
    fn = api.calculate_fragment_interactions
    with pytest.raises(TypeError, match="boolean"):
        fn(pose, backend.xp.zeros_like(pose.block_type_ind), sfxn=None)
    with pytest.raises(ValueError, match="sfxn is required"):
        fn(pose, backend.array(_partner_mask(pose, mapping)), sfxn=None)


def test_duplicate_ligand_names_require_same_fragment_layout(api):
    struct, path, prep = load_fixture()
    ann = annotate_at_bridge(struct, prep)
    lig = ann[ann.res_name == LIGAND_RES_NAME]
    dup = lig.copy()
    dup.res_id[:] = lig.res_id[0] + 1
    dup.tmol_fragment_id[:] = 3 - dup.tmol_fragment_id
    with pytest.raises(LigandPreparationError, match="same name"):
        _prepare_frags(api, lig + dup, path)


@pytest.mark.parametrize(
    "default_id,assignments,match",
    [
        (2, [(["C1", "C2", "H1"], 1)], "at least 3 heavy atoms"),
        (1, [(["C1", "C2", "C3"], 2), (["H1"], 0)], "positive"),
    ],
)
def test_prepare_ligands_rejects_invalid_fragment_annotations(
    api, default_id, assignments, match
):
    struct, path, _ = load_fixture("egfr")
    ann = struct.copy()
    lm = ann.res_name == LIGAND_RES_NAME
    fids = np.zeros(ann.array_length(), np.int32)
    fids[lm] = default_id
    for atoms, fid in assignments:
        fids[lm & np.isin(ann.atom_name, atoms)] = fid
    ann.set_annotation(FRAGMENT_ID_ANNOTATION, fids)
    with pytest.raises(
        LigandPreparationError,
        match=f"invalid {FRAGMENT_ID_ANNOTATION} annotation.*{match}",
    ):
        _prepare_frags(api, ann, path)


def test_fragment_mapping_is_stable_for_atom_array_stack(fragment_stack):
    pose, m = fragment_stack, fragment_stack.split_block_mapping
    assert pose.n_poses == 2 and len(m.entries) == 4
    p0_inds = {e.block_ind for e in _pose0_entries(m)}
    assert len(p0_inds) == 2
    for b in p0_inds:
        assert {e.pose_ind for e in m.entries if e.block_ind == b} == {0, 1}
    assert pose.clone().split_block_mapping is m
    sm = pose.split(1).split_block_mapping
    assert len(sm.entries) == 2 and {e.pose_ind for e in sm.entries} == {0}
    assert len({e.block_ind for e in sm.entries}) == 2


def test_unsplit_pose_stack_two_pose_stack(fragment_stack):
    assert len(fragment_stack) == 2
    res = unsplit_pose_stack(fragment_stack)
    assert len(res) == 2 and res.split_block_mapping is None
    assert all(LIGAND_RES_NAME in block_type_names(res, p) for p in range(2))


def test_fragmented_ligand_export_restores_original_residue(backend, api, device):
    pose, ctx, m = build_fragmented(device)
    pose = attr.evolve(pose, coords=backend.array(to_numpy(pose.coords).copy()))
    assert pose.split_block_mapping is m
    co = ctx.canonical_ordering
    split = api.atom_array_from_pose_stack(pose, co, merge_fragments=False)
    restored = api.recombine_fragmented_ligands(split, pose)
    merged = api.atom_array_from_pose_stack(pose, co)
    assert_array_equal(merged.res_name, restored.res_name)
    assert_array_equal(merged.res_id, restored.res_id)
    pfx = f"{LIGAND_RES_NAME}."
    assert not np.any(np.char.startswith(merged.res_name, pfx))
    p0 = _pose0_entries(m)
    exp_ids = {
        (
            int(pose.pdb_info.residue_labels[e.pose_ind, e.block_ind]),
            _bt(pose, e.pose_ind, e.block_ind).name,
        )
        for e in p0
    }
    assert {
        (int(r), str(n))
        for r, n in zip(split.res_id, split.res_name)
        if str(n).startswith(pfx)
    } == exp_ids

    if backend.framework == "torch":
        from tmol.io._canonical import _atom_records_from_pose_stack as records
    else:
        records = api.io.atom_records_from_pose_stack

    s_ids = {r["resi"] for r in records(pose, merge_fragments=False)}
    m_ids = {r["resi"] for r in records(pose)}
    fl = {lbl for lbl, _ in exp_ids}
    assert (
        fl <= s_ids
        and fl.isdisjoint(m_ids)
        and {e.orig_residue_label for e in p0} <= m_ids
    )


def test_fragmented_ligand_preserves_atom37_routing(api, backend, device):
    struct, path, prep = load_fixture()
    ann = annotate_at_bridge(struct, prep)
    _, ctx, _ = build_complex(ann, path, device)
    atoms, xyz = atomized_atom37(ann)

    def make(builder=None, *, optimize=False):
        return backend.atom37_pose(
            backend.array(xyz.copy()), atoms, ctx, builder=builder, optimize=optimize
        )

    pose, pb = make(optimize=True)
    assert len(pose.split_block_mapping.entries) == 2
    assert bool(backend.xp.isfinite(pose.coords[pose.real_atoms]).all())
    assert np.count_nonzero(pb()) > 0

    bldr = api.io.prepare_atom37_pose_builder(atoms, ctx)
    prepped, pb = make(bldr)
    assert len(prepped.split_block_mapping.entries) == 2 and np.count_nonzero(pb()) > 0

    xyz[:, :, 1, 0] += 0.25
    exp, _ = make()
    act, _ = make(bldr)
    backend.assert_close(act.coords, exp.coords, rtol=1.3e-6, atol=1e-5)


def test_pose_stack_builder_preserves_fragment_mapping(api, backend, device):
    pose, ctx, m = build_fragmented(device)
    bdev = (
        backend.module.device(device.type) if backend.framework == "torch" else device
    )
    batched = api.PoseStackBuilder.from_poses([pose, pose], device=bdev)
    assert batched.device == batched.coords.device
    bm = batched.split_block_mapping
    assert bm is not None and len(bm.entries) == 2 * len(m.entries)
    assert {e.pose_ind for e in bm.entries} == {0, 1}

    def _orig(p, mp):
        bts = p.packed_block_types.active_block_types
        return {bts[e.orig_block_type_ind].name for e in mp.entries}

    assert _orig(batched, bm) == _orig(pose, m)
    parts = _partner_mask(batched, bm)
    sfxn = api.beta2016_score_function(device=device, param_db=ctx.parameter_database)
    inter = api.calculate_fragment_interactions(
        batched, backend.array(parts.copy()), sfxn=sfxn, sum_terms=False
    ).scores
    backend.assert_close(inter[:, 0], inter[:, 1], rtol=1.3e-6, atol=1e-5)

    first = bm.entries[0]
    parts[first.pose_ind, first.block_ind] = True
    with pytest.raises(ValueError, match="must not include ligand fragment"):
        api.calculate_fragment_interactions(batched, backend.array(parts), sfxn=sfxn)


@pytest.mark.parametrize(
    ("target", "fragmentation"),
    [("ace", "bridge"), ("cox1", "bridge"), ("hsp90", "bridge"), ("ace", "multi")],
)
def test_fragmented_ligand_ddg_and_total_pose_parity(
    target, fragmentation, api, backend, device
):
    struct, path, prep = load_fixture(target)
    if fragmentation == "bridge":
        ann = annotate_at_bridge(struct, prep)
    else:
        cuts = (
            ("C1", "C2"),
            ("C3", "C4"),
            ("C5", "C9"),
            ("C11", "C12"),
            ("C15", "C16"),
        )
        ann = annotate_at_cuts(struct, prep, cuts)

    whole, orig_ctx, _ = build_complex(struct, path, device)
    split, ctx, m = build_complex(ann, path, device)
    entries = _pose0_entries(m)
    if fragmentation == "multi":
        assert len(entries) >= 3
        hv = {
            a.name
            for a in prep.residue_type.atoms
            if not a.atom_type.upper().startswith("H")
        }
        assert (
            min(
                sum(a.name in hv for a in split.block_type(0, e.block_ind).atoms)
                for e in entries
            )
            == 3
        )

    w_mask = np.array(block_type_names(whole)) == LIGAND_RES_NAME
    s_mask = np.zeros(split.max_n_blocks, bool)
    s_mask[[e.block_ind for e in entries]] = True

    def eval_ddg(pose, db, lig):
        sf = api.beta2016_score_function(device=device, param_db=db)
        part = ~lig & (to_numpy(pose.block_type_ind[0]) >= 0)
        return sf, part, backend.interface_scores(pose, sf, lig, part)

    w_sf, _, w_ddg = eval_ddg(whole, orig_ctx.parameter_database, w_mask)
    s_sf, parts, s_ddg = eval_ddg(split, ctx.parameter_database, s_mask)
    attr_ddg = api.calculate_fragment_interactions(
        split, backend.array(parts[None]), mapping=m, sfxn=s_sf, sum_terms=False
    ).scores.sum(2)

    def cmp(a, e):
        backend.assert_close(a, e, rtol=1e-3, atol=1e-3)

    cmp(s_ddg, w_ddg)
    backend.assert_close(attr_ddg, s_ddg, rtol=1e-5, atol=1e-5)
    cmp(attr_ddg, w_ddg)
    cmp(s_ddg.sum(0), w_ddg.sum(0))
    for w in (False, True):
        cmp(
            s_sf.render_whole_pose_scoring_module(split)(
                split.coords, sum_terms=w, apply_weights=w
            ),
            w_sf.render_whole_pose_scoring_module(whole)(
                whole.coords, sum_terms=w, apply_weights=w
            ),
        )

    if target == "ace" and fragmentation == "bridge":
        _, wg = backend.score_and_grad(whole, w_sf)
        _, sg = backend.score_and_grad(split, s_sf)
        assert np.isfinite(wg).all() and np.isfinite(sg).all()
        lig = int(np.flatnonzero(w_mask)[0])
        off, idxs = (
            int(whole.block_coord_offset[0, lig]),
            whole.block_type(0, lig).atom_to_idx,
        )
        for e in entries:
            atoms, st = split.block_type(0, e.block_ind).atoms, int(
                split.block_coord_offset[0, e.block_ind]
            )
            _strict_close(
                sg[0, st : st + len(atoms)],
                wg[0, [off + idxs[a.name] for a in atoms]],
                rtol=1e-3,
                atol=1e-3,
            )


def test_unsplit_build_coords_fragment_atoms_at_original_positions(reconstruction):
    """Every fragment atom goes back to its original ligand slot."""
    r = reconstruction
    coords, sts = map(to_numpy, (r.pose.coords, r.pose.block_coord_offset))
    for p, row in enumerate(r.rows):
        for b, (_, kind, src) in enumerate(row):
            if kind == "group":
                for e in r.groups[src]:
                    old, idxs = sts[p, e.block_ind], np.asarray(
                        e.split_to_orig_atom_inds
                    )
                    assert_array_equal(
                        r.coords[p, r.offsets[p, b] + idxs],
                        coords[p, old : old + len(idxs)],
                    )


def test_unsplit_build_coords_non_fragment_blocks_unchanged(reconstruction):
    r = reconstruction
    coords, sts = map(to_numpy, (r.pose.coords, r.pose.block_coord_offset))
    sz = to_numpy(r.pose.packed_block_types.n_atoms)
    for p, row in enumerate(r.rows):
        for b, (t, kind, src) in enumerate(row):
            if kind == "orig":
                old, new = sts[p, src], r.offsets[p, b]
                assert_array_equal(
                    r.coords[p, new : new + sz[t]], coords[p, old : old + sz[t]]
                )


def test_unsplit_connections_intra_fragment_bond_removed(reconstruction):
    r = reconstruction
    lig = r.remap[0][
        min(e.block_ind for e in _pose0_entries(r.pose.split_block_mapping))
    ]
    assert lig >= 0 and (r.connections[0, lig, :, 0] == -1).all()


def test_unsplit_connections_non_fragment_block_connections_preserved(reconstruction):
    r = reconstruction
    sp = {(e.pose_ind, e.block_ind) for e in r.pose.split_block_mapping.entries}
    old_c = to_numpy(r.pose.inter_residue_connections)
    for p, mp in enumerate(r.remap):
        for old, new in mp.items():
            if new >= 0 and (p, old) not in sp:
                n = len(r.pose.block_type(p, old).connections)
                assert_array_equal(
                    r.connections[p, new, :n, 0],
                    [mp.get(x, -1) for x in old_c[p, old, :n, 0]],
                )


def test_unsplit_chain_and_pdb_shape_and_metadata(reconstruction):
    r = reconstruction
    assert r.chains.shape == r.info.residue_labels.shape == r.shape
    ch, lbl = to_numpy(r.pose.chain_id), r.pose.pdb_info.residue_labels
    for p, mp in enumerate(r.remap):
        for old, new in mp.items():
            if new >= 0:
                assert (
                    ch[p, old] == r.chains[p, new]
                    and lbl[p, old] == r.info.residue_labels[p, new]
                )


def test_unsplit_pose_stack_no_split_mapping_is_noop(device):
    """With no split_block_mapping, unsplit_pose_stack is a near-identity."""
    struct, path, _ = load_fixture()
    whole, _, _ = build_complex(struct, path, device)
    assert whole.split_block_mapping is None
    res = unsplit_pose_stack(whole)
    assert res.split_block_mapping is None and res.n_poses == whole.n_poses


def test_unsplit_pose_stack_block_count_decreases_by_one(device):
    """Two fragment blocks collapse into one original block, reducing the count by 1."""
    pose, _, _ = build_fragmented(device)
    nb = np.count_nonzero(to_numpy(pose.block_type_ind) >= 0)
    res = unsplit_pose_stack(pose)
    assert np.count_nonzero(to_numpy(res.block_type_ind) >= 0) == nb - 1


def test_unsplit_pose_stack_original_block_type_restored(device):
    """The original ligand type (LG1) is present; fragment types (LG1.1, LG1.2) are gone."""
    names = block_type_names(_unsplit(device)[1])
    assert LIGAND_RES_NAME in names
    assert f"{LIGAND_RES_NAME}.1" not in names and f"{LIGAND_RES_NAME}.2" not in names


def test_unsplit_pose_stack_clears_split_block_mapping(device):
    """The result always has split_block_mapping=None."""
    assert _unsplit(device)[1].split_block_mapping is None


def test_unsplit_pose_stack_fragment_atom_coords_preserved(device):
    """Every atom in the unsplit ligand block carries coordinates from its fragment."""
    pose, res = _unsplit(device)
    off = int(res.block_coord_offset[0, block_type_names(res).index(LIGAND_RES_NAME)])
    restored, split = to_numpy(res.coords[0]), to_numpy(pose.coords[0])
    for e in _pose0_entries(pose.split_block_mapping):
        st, n = int(pose.block_coord_offset[0, e.block_ind]), len(
            _bt(pose, 0, e.block_ind).atoms
        )
        assert len(e.split_to_orig_atom_inds) == n
        _strict_close(restored[off + e.split_to_orig_atom_inds], split[st : st + n])


def test_fragment_mapping_normalizes_legacy_records(
    backend, fragment_pose, ubiquitin, api, device
):
    m, exp = _legacy_mapping((0, 3, 8), (0, 1, 7), (1, 3, 8), (1, 1, 7)), [3, 1, 7, 5]
    if backend.framework == "torch":
        from tmol.score._fragment_interactions import _fragment_mapping_data

        data = _fragment_mapping_data(fragment_pose, m)
        assert _fragment_mapping_data(fragment_pose, m) is data
        backend.assert_close(data.record_linear_indices, backend.array(exp, np.int64))
        recs = data.fragment_records
    else:
        from tmol_core.scoring.fragment_interactions import fragment_mapping_plan

        assert fragment_mapping_plan(m, 2, 4).record_linear_indices == tuple(exp)
        pose = api.PoseStackBuilder.from_poses([ubiquitin(4)] * 2, device=device)
        sc = api.render_fragment_interactions(
            pose,
            backend.array([[True, False, True, False]] * 2),
            api.beta2016_score_function(device=device),
            mapping=m,
        )
        backend.assert_close(sc.indices, backend.array([1, 3], np.int32))
        recs = sc.mapping
    assert [r.block_index for r in recs] == [1, 3]


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        (SplitBlockMapping(entries=()), "no entries for pose 0"),
        (_legacy_mapping((0, 1, 7), (1, 2, 7)), "identical block topology"),
        (_legacy_mapping((0, 4, 7), (1, 4, 7)), "outside the pose stack"),
        (_legacy_mapping((0, 1, 7), (0, 1, 7), (1, 1, 7)), "duplicate columns"),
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


def _fragment_reducer(backend, mask, count, **opts):
    if backend.framework == "torch":
        from tmol.score._fragment_interactions import _sum_fragment_partner_scores

        frags = backend.module.arange(count, device=backend.device)
        return lambda s: _sum_fragment_partner_scores(s, mask, frags, **opts)

    from tmol_jax.score.fragment_interactions import _fragment_values

    p, b = mask.shape
    pairs = backend.array(np.indices((p, b, b), np.int32).reshape(3, -1))
    cols = np.arange(b, dtype=np.int32)
    cols[count:] = -1
    ca = backend.array(cols)
    return lambda s: _fragment_values(
        s.reshape(s.shape[0], -1), pairs, ca, mask, n_fragments=count, sum_terms=False
    )


def _fragment_inputs(backend, shape, cutoff):
    if backend.framework == "torch":
        t = backend.module
        o = dict(
            device=backend.device,
            generator=t.Generator(device=backend.device).manual_seed(17),
        )
        return t.randn(shape, **o), t.rand(shape[1:3], **o) > cutoff
    rng = np.random.default_rng(17)
    return (
        backend.array(rng.standard_normal(shape, dtype=np.float32)),
        backend.array(rng.random(shape[1:3]) > cutoff),
    )


@pytest.mark.parametrize("n_fragments", [1, 5])
def test_fragment_partner_reduction_matches_loop(backend, n_fragments):
    scores, mask = _fragment_inputs(backend, (3, 2, 9, 9), 0.3)
    red = _fragment_reducer(
        backend, mask, n_fragments, max_workspace_bytes=4 * 3 * 2 * 9 * scores.itemsize
    )

    def ref(v):
        return backend.xp.stack(
            [
                (v[:, :, i, :] * mask[None]).sum(2)
                + (v[:, :, :, i] * mask[None]).sum(2)
                for i in range(n_fragments)
            ],
            axis=2,
        )

    if backend.framework == "torch":
        t = backend.module
        scores.requires_grad_()
        exp, act = ref(scores), red(scores)
        t.testing.assert_close(act, exp)
        eg = t.autograd.grad(exp.sum(), scores, retain_graph=True)[0]
        t.testing.assert_close(t.autograd.grad(act.sum(), scores)[0], eg)
    else:
        exp, eg = backend.scorer_value_and_grad(ref, scores)
        act, g = backend.scorer_value_and_grad(red, scores)
        _strict_close(act, exp, rtol=1.3e-6, atol=1e-5)
        assert_array_equal(g, eg, strict=True)


def test_fragment_partner_reduction_accepts_no_fragments(backend):
    scores = backend.array(np.zeros((3, 2, 9, 9), np.float32))
    red = _fragment_reducer(backend, backend.array(np.zeros((2, 9), bool)), 0)
    if backend.framework == "torch":
        scores.requires_grad_()
    res = red(scores)
    assert (
        res.shape == (3, 2, 0)
        and res.dtype == scores.dtype
        and res.device == scores.device
    )
    if backend.framework == "torch":
        assert res.requires_grad
    _, gradient = backend.scorer_value_and_grad(red, scores)
    assert not np.count_nonzero(gradient)


@pytest.mark.benchmark(group="fragment_partner_reduction")
def test_fragment_partner_reduction_benchmark(benchmark, backend):
    scores, mask = _fragment_inputs(backend, (22, 8, 100, 100), 0.2)
    red = _fragment_reducer(backend, mask, 7)

    def run():
        res = red(scores)
        backend.synchronize(res)
        return res

    run()
    assert benchmark(run).shape == (22, 8, 7)


def test_fragment_cut_at_linear_centre_preserves_torsions(
    tmp_path, api, backend, device
):
    """Split 4-octyne across the triple bond and across either adjacent bond."""
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "CCCC#CCCC", res_name=LIGAND_RES_NAME, protonate=False, seed=1
    )
    prep, path = api.ligand.prepare_single_ligand(info), tmp_path / "octyne.tmol"
    api.ligand.write_params_file(prep, path)
    struct = info.atom_array[info.atom_array.element != "H"]
    struct.chain_id[:] = "A"
    whole, ctx, _ = build_complex(struct, path, device)
    src = _bt(whole, 0, 0)

    def eval_pose(pose, context, order):
        sc = single_term(
            api, context.parameter_database, device, "genbonded"
        ).render_whole_pose_scoring_module(pose)
        with backend.double_precision():
            coords = backend.array(to_numpy(whole.coords), np.float64)
            return backend.scorer_value_and_grad(lambda x: sc(x[:, order]), coords)

    exp = eval_pose(whole, ctx, slice(None))
    assert np.linalg.norm(exp[1]) > 0
    for cut in [("C3", "C4"), ("C4", "C5"), ("C5", "C6")]:
        pose, context, m = build_complex(
            annotate_at_cuts(struct, prep, [cut]), path, device
        )
        assert len(m.entries) == 2
        order = [
            src.atom_to_idx[a.name]
            for idx in pose.block_type_ind[0].tolist()
            for a in pose.packed_block_types.active_block_types[idx].atoms
        ]
        for val, ref in zip(
            eval_pose(pose, context, backend.array(order)), exp, strict=True
        ):
            assert_allclose(val, ref, rtol=1e-6, atol=1e-6, equal_nan=False)
