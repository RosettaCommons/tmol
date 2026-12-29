"""Rotamer geometry, model export and sampler ownership of copied atoms."""

import gc
from types import SimpleNamespace
import weakref

import attr
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.data import data_path
from tests.scientific.score.dunbrack import (
    own_chi_pose,
    sampler_ubiquitin,
    target_types,
)
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.fingerprint import (
    AtomFingerprint,
    MCFingerprint,
    annotate_residue_type_with_sampler_fingerprints,
    create_mainchain_fingerprint,
    create_non_sidechain_fingerprint,
    prepare_pbt_atom_copy_plan,
)
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy

FOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
CANONICAL = (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
).split()


@pytest.fixture
def samplers(default_database, device):
    return (
        get_runtime().dunbrack_sampler(default_database, device=device),
        FixedAAChiSampler(),
    )


def rotamer_task(poses, samplers, *, repack=True, masks=None, fixed=None):
    task = PackerTask(poses, PackerPalette())
    if repack:
        task.restrict_to_repacking()
    if fixed is not None:
        task.disable_packing_by_block_mask(fixed)
    ms = [None] * len(samplers) if masks is None else masks
    for s, m in zip(samplers, ms, strict=True):
        if m is None:
            task.add_conformer_sampler(s)
        else:
            task.add_conformer_sampler_by_block_mask(s, m)
    return SetPackerTask.from_packer_task(task)


@pytest.fixture
def annotate(backend, default_database, samplers):
    def prepare(rt):
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import _annotate_restype

            _annotate_restype(rt, samplers, default_database.chemical)
        else:
            from tmol_jax.pack.samplers import annotate_residue_kinematics

            annotate_residue_kinematics(rt)
            annotate_residue_type_with_sampler_fingerprints(
                rt, samplers, default_database.chemical
            )

    return prepare


@pytest.fixture
def residue_ops(backend):
    if backend.framework == "torch":
        from tmol.pack.rotamer import _samplers as ops

        return SimpleNamespace(
            annotate=ops._construct_single_residue_kinforest,
            sidechain=ops._bfs_sidechain_atoms,
            mainchain=ops._create_mainchain_fingerprint,
            non_sidechain=ops._create_non_sidechain_fingerprint,
            merge=ops._find_unique_fingerprints,
        )
    from tmol_jax.pack.samplers import annotate_residue_kinematics

    return SimpleNamespace(
        annotate=annotate_residue_kinematics,
        sidechain=lambda rt, roots: sidechain_region(rt, roots)[1],
        mainchain=create_mainchain_fingerprint,
        non_sidechain=create_non_sidechain_fingerprint,
        merge=prepare_pbt_atom_copy_plan,
    )


@pytest.mark.parametrize("via", ["annotate", "residue_ops"])
def test_annotate_restypes_and_kinematics(
    fresh_default_restype_set, annotate, residue_ops, via
):
    fn = annotate if via == "annotate" else residue_ops.annotate
    for rt in fresh_default_restype_set.residue_types:
        fn(rt)
        forest = rt.rotamer_kinforest
        for field in ("nodes", "scans", "gens", "n_scans_per_gen", "dofs_ideal"):
            assert isinstance(getattr(forest, field), np.ndarray)
        assert forest.dofs_ideal.shape == (rt.n_atoms, 9)
        for field in ("kinforest_idx", *FOREST_FIELDS):
            col = getattr(forest, field)
            assert isinstance(col, np.ndarray) and col.shape == (rt.n_atoms,)


@pytest.fixture
def packed_types(
    api,
    backend,
    device,
    fresh_default_restype_set,
    default_database,
    annotate,
    samplers,
):
    def build(names, *, fixed_only=False):
        types = fresh_default_restype_set
        residues = [types.restype_map[name][0] for name in names]
        chemical = default_database.chemical
        pbt = api.PackedBlockTypes.from_restype_list(
            chemical, types, residues, device=device
        )
        if not fixed_only:
            for rt in residues:
                annotate(rt)
        if backend.framework == "torch":
            from tmol.pack.rotamer import _build_rotamers as builder

            if fixed_only:
                builder._annotate_everything(chemical, (FixedAAChiSampler(),), pbt)
            else:
                builder._annotate_packed_block_types(pbt)
        else:
            api.pack.prepare_rotamer_kinematics(pbt)
            api.pack.prepare_atom_copy_plan(
                pbt, (FixedAAChiSampler(),) if fixed_only else samplers
            )
        return pbt

    return build


def _stack(api, poses, device):
    return api.PoseStackBuilder.from_poses(poses, device=device)


def _build(api, poses, task, db):
    return api.pack.build_rotamers(poses, task, db.chemical)


def conformer_geometry(pbt, indices, offsets):
    from tmol_jax.pack.rotamers import ConformerGeometry

    lay = prepare_conformer_layout(
        pbt.rotamer_kinforest, pbt.max_n_atoms, to_numpy(pbt.n_atoms), indices, offsets
    )
    assert lay.forest.flags.c_contiguous
    return ConformerGeometry(lay, pbt.device)


@pytest.mark.parametrize("mixed", [False, True], ids=["leu", "leu-met"])
def test_construct_scans_for_rotamers(mixed, packed_types, backend):
    pbt = packed_types(["LEU", "MET"] if mixed else ["LEU"])
    inds = np.array([0, 1, 1] if mixed else [0, 0, 0], np.int32)
    f = pbt.rotamer_kinforest
    if backend.framework == "torch":
        from tmol.pack.rotamer._build_rotamers import _construct_scans_for_conformers
        from tmol_core.array import host_offsets

        cnts = pbt.n_atoms[backend.array(inds, np.int64)]
        nodes, scans, gens = _construct_scans_for_conformers(
            pbt, inds, cnts, host_offsets(to_numpy(cnts))
        )
    else:
        nodes, scans, gens = map(to_numpy, conformer_geometry(pbt, inds, None).plans[0])

    exp_n, exp_s = [], []
    for gen in range(3):
        a0 = s0 = 0
        for i in inds:
            (a, b), (end, stop) = f.gens[i, gen : gen + 2]
            loc = f.nodes[i, a:end].copy()
            loc[1 if gen == 0 else 0 :] += a0
            exp_n.append(loc)
            exp_s.append(f.scans[i, b:stop] + s0)
            a0 += pbt.active_block_types[i].n_atoms
            s0 += int(end - a)
    assert_array_equal(np.concatenate(exp_n), nodes)
    assert_array_equal(np.concatenate(exp_s), scans)
    assert_array_equal(f.gens[0] + 2 * f.gens[inds[1]], gens)


def _assert_valid_rot_types(pose, r):
    np.testing.assert_array_less(
        to_numpy(r.block_type_ind_for_rot),
        len(pose.packed_block_types.active_block_types),
    )


def check_forest(backend, pbt, indices, offsets, *, host_counts=False):
    inds, offs = np.asarray(indices, np.int32), np.asarray(offsets, np.int64)
    res = [pbt.active_block_types[i] for i in inds]
    if backend.framework == "torch":
        from tmol.pack.rotamer._build_rotamers import (
            _construct_kinforest_for_conformers as build_kf,
        )

        cnts = backend.array([rt.n_atoms for rt in res], np.int32)
        f = build_kf(
            pbt,
            inds,
            int(cnts.sum()),
            cnts.cpu() if host_counts else cnts,
            offs,
            backend.device,
        )
        fs = [getattr(f, k) for k in FOREST_FIELDS]
        assert all(x.is_contiguous() for x in fs)
    else:
        fs = conformer_geometry(pbt, inds, offs).forest.T

    for k, got in zip(FOREST_FIELDS, fs, strict=True):
        exp, st = [np.array([-1 if k == "id" else 0], np.int32)], 1
        for rt, off in zip(res, offs):
            v = getattr(rt.rotamer_kinforest, k).copy()
            if k == "id":
                v += off
            elif k != "doftype":
                v += st
                if k == "parent":
                    v[0] = 0
            exp.append(v)
            st += rt.n_atoms
        assert got.device == backend.device
        assert_array_equal(np.concatenate(exp), to_numpy(got), strict=True)


@pytest.mark.parametrize("padded", [False, True], ids=["compact", "padded"])
def test_construct_kinforest_for_rotamers(backend, packed_types, padded):
    pbt = packed_types(["LEU", "MET"])
    leu = pbt.active_block_types[0]
    check_forest(backend, pbt, [0], [0 if padded else 1])
    assert leu.n_atoms == pbt.max_n_atoms
    off = pbt.max_n_atoms if padded else leu.n_atoms
    check_forest(backend, pbt, [0, 0], [0, off], host_counts=True)


@pytest.mark.parametrize("indices", [[], [2, 1, 0, 1, 2]])
@pytest.mark.parametrize("terminal_offset", [False, True])
def test_conformer_kinforest_ragged_layout(
    backend, packed_types, indices, terminal_offset
):
    pbt = packed_types(["TRP", "GLY", "LEU"], fixed_only=True)
    offs = np.arange(len(indices) + int(terminal_offset)) * (pbt.max_n_atoms + 7)
    check_forest(backend, pbt, indices, offs)


def test_build_rotamers_smoke(
    api, backend, ubiquitin, device, default_database, samplers
):
    poses = _stack(api, [ubiquitin(11), ubiquitin(10)], device)
    task = rotamer_task(poses, samplers, repack=False)
    poses, first = _build(api, poses, task, default_database)
    _, cached = _build(api, poses, task, default_database)
    backend.assert_close(cached.coords, first.coords, atol=1e-5, rtol=1.3e-6)
    backend.assert_close(cached.block_type_ind_for_rot, first.block_type_ind_for_rot)


@pytest.fixture
def repacked_ubiquitin(api, ubiquitin, samplers, default_database):
    poses = ubiquitin(75)
    return api.pack.build_rotamers(
        poses, rotamer_task(poses, samplers), default_database.chemical
    )


def test_write_rotamers_pdb(repacked_ubiquitin):
    poses, r = repacked_ubiquitin
    pbt = poses.packed_block_types
    models = r.to_atom_array(pbt).get_annotation("model")
    assert len(np.unique(models)) == r.n_rotamers_total
    assert_array_equal(
        np.bincount(models), to_numpy(pbt.n_atoms)[to_numpy(r.block_type_ind_for_rot)]
    )


def test_build_some_rotamers(repacked_ubiquitin):
    poses, r = repacked_ubiquitin
    atoms = r.to_atom_array(poses.packed_block_types)
    gold = np.array(
        [
            (float(s[30:38]), float(s[38:46]), float(s[46:54]))
            for s in data_path("gold_repack_1ubq_rotamers.pdb").read_text().splitlines()
            if s.startswith("ATOM")
        ]
    )
    assert gold.shape == atoms.coord.shape
    assert_allclose(atoms.coord, gold, atol=1e-3)


def test_build_lots_of_rotamers(api, ubiquitin, device, default_database, samplers):
    poses = _stack(api, [ubiquitin(76)] * 2, device)
    poses, r = _build(api, poses, rotamer_task(poses, samplers), default_database)
    _assert_valid_rot_types(poses, r)
    coords = to_numpy(r.coords)
    assert len(coords) > 0 and len(coords) % 2 == 0
    np.testing.assert_almost_equal(*np.split(coords, 2), decimal=4)


@pytest.mark.parametrize("fix_blocks", [False, True], ids=["all", "fixed"])
def test_batched_repacking(
    api, backend, ubiquitin, device, default_database, samplers, fix_blocks
):
    poses = _stack(api, [ubiquitin(76)] * 6, device)
    fixed = np.zeros(poses.block_type_ind.shape, dtype=bool)
    if fix_blocks:
        fixed[0, :4] = fixed[0, 7:13] = fixed[0, 15:19] = fixed[0, 20:28] = True
        fixed[1, [18, 31, 52]] = True
    fx = backend.array(fixed) if fix_blocks else None
    poses, r = _build(
        api, poses, rotamer_task(poses, samplers, fixed=fx), default_database
    )
    assert r.n_rots_for_pose.shape == (6,) and np.all(to_numpy(r.n_rots_for_pose) > 0)
    if fix_blocks:
        p, blk = np.nonzero(fixed)
        assert_array_equal(to_numpy(r.n_rots_for_block)[fixed], 1)
        rot = to_numpy(r.rot_offset_for_block)[fixed]
        p_r, b_r, kinds, offs = (
            to_numpy(getattr(r, k))
            for k in (
                "pose_for_rot",
                "block_ind_for_rot",
                "block_type_ind_for_rot",
                "coord_offset_for_rot",
            )
        )
        assert_array_equal(p_r[rot], p)
        assert_array_equal(b_r[rot], blk)
        assert_array_equal(kinds[rot], to_numpy(poses.block_type_ind)[fixed])
        cnts = to_numpy(poses.packed_block_types.n_atoms)[kinds[rot]]
        sts = to_numpy(poses.block_coord_offset64)[fixed]
        for i, st, off, n in zip(p, sts, offs[rot], cnts, strict=True):
            a, b = poses.coords[i, st : st + n], r.coords[off : off + n]
            backend.assert_close(a, b, atol=1e-3, rtol=1e-5)


def test_hbond_rotamer_scores_match_block_pairs(
    api, backend, device, ubq_pdb, default_database, samplers
):
    breaks = np.zeros((1, 13, 2), dtype=bool)
    breaks[0, 0, 0] = breaks[0, -1, 1] = True
    part = api.pose_stack_from_file(
        ubq_pdb,
        device=device,
        residue_start=1,
        residue_end=14,
        res_not_connected=backend.array(breaks),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose = _stack(api, [part] * 2, device)
    pose, r = _build(api, pose, rotamer_task(pose, samplers), default_database)
    _assert_valid_rot_types(pose, r)
    vals, (owners, left, right) = backend.single_channel_rotamer_scores(
        "hbond", default_database, pose, r
    )
    score = backend.term_renderer("hbond", default_database, pose, block_pairs=True)()
    coords = to_numpy(pose.coords).copy()
    rc, ps, bs, offs = (
        to_numpy(getattr(r, k))
        for k in ("coords", "pose_for_rot", "block_ind_for_rot", "coord_offset_for_rot")
    )
    sts = to_numpy(pose.block_coord_offset)
    cnts = to_numpy(pose.packed_block_types.n_atoms)[to_numpy(pose.block_type_ind)]

    for rot in (16, 35, 56, 63, 67, 84, 41, 88, 434):
        p, b = ps[rot], bs[rot]
        st, off, n = sts[p, b], offs[rot], cnts[p, b]
        coords[p, st : st + n] = rc[off : off + n]
        x = backend.array(coords)
        if backend.framework == "torch":
            x.requires_grad_()
        sc = to_numpy(score(x))[0]
        diag = (left == rot) & (right == rot)
        assert np.all(owners[diag] == p)
        assert_allclose(vals[diag].sum(), sc[p, b, b])

    for i, j in ((41, 41), (88, 434)):
        pair = (left == i) & (right == j)
        assert ps[i] == ps[j] and np.all(owners[pair] == ps[i])
        e = vals[pair].sum()
        assert e != 0
        assert_allclose(e, sc[ps[i], bs[i], bs[j]])


@pytest.fixture(params=[False, True])
def ownership(request, backend, api, ubq_pdb, default_database, device):
    """Compare each sampler on fresh chemistry before sharing the same pose."""
    resolver = backend.dunbrack_tables(default_database)
    mapping = resolver.all_table_indices.copy()
    if backend.framework == "torch":
        mapping.loc["XIL"] = mapping.loc["ILE"]
    else:
        mapping["XIL"] = mapping["ILE"]
    pair = (
        api.pack.DunbrackChiSampler(attr.evolve(resolver, all_table_indices=mapping)),
        api.pack.DunbrackChiSampler(resolver),
    )
    if request.param:
        pair = pair[::-1]

    def build(pose, selected, masks=None):
        if masks is not None:
            masks = [*masks, None]
        task = rotamer_task(pose, (*selected, FixedAAChiSampler()), masks=masks)
        _, rotamers = api.pack.build_rotamers(pose, task, default_database.chemical)
        results = []
        types = to_numpy(pose.block_type_ind)
        for p, block in np.argwhere(np.isin(types, target_types(pose))):
            bt = pose.packed_block_types.active_block_types[types[p, block]]
            first = int(rotamers.rot_offset_for_block[p, block])
            n = int(rotamers.n_rots_for_block[p, block])
            starts = rotamers.coord_offset_for_rot[first : first + n]
            results.append(
                rotamers.coords[starts[:, None] + backend.xp.arange(bt.n_atoms)]
            )
        return results

    expected = []
    for s in pair:
        fresh, _ = own_chi_pose(ubq_pdb, device, gapped=True)
        expected.append(build(fresh, [s])[0])
    assert all(len(c) > 0 for c in expected)
    return pair, build, expected


def test_sampler_switch_preserves_fresh_copy_geometry(
    ownership, ubq_pdb, device, backend
):
    pair, build, expected = ownership
    shared, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    for index in (0, 1, 0, 1):
        backend.assert_close(
            build(shared, [pair[index]])[0], expected[index], rtol=0, atol=2e-5
        )


def test_same_sampler_class_can_have_different_ownership_in_one_task(
    ownership, ubq_pdb, device, backend
):
    pair, build, expected = ownership
    shared2, _ = own_chi_pose(ubq_pdb, device, gapped=True, n_poses=2)
    first = np.zeros(shared2.block_type_ind.shape, dtype=bool)
    first[0] = True
    actual = build(shared2, pair, [backend.array(first), backend.array(~first)])
    for got, want in zip(actual, expected, strict=True):
        backend.assert_close(got, want, rtol=0, atol=2e-5)


def test_copy_source_is_union_of_nonnested_regions(device, backend):
    if backend.framework == "torch":
        from tmol.pack.rotamer._samplers import _find_unique_fingerprints as pack
    else:
        pack = prepare_pbt_atom_copy_plan

    toks = [AtomFingerprint(0, i, 0, 6) for i in range(3)]

    def fp(ats):
        sel = tuple(toks[i] for i in ats)
        return MCFingerprint(
            np.array(ats, dtype=np.int32), sel, sel, {toks[i]: i for i in ats}
        )

    rt = SimpleNamespace(
        mc_fingerprints={"left": fp([0, 1]), "right": fp([0, 2])},
        _mc_sampler_labels={"left": ("left", 0), "right": ("right", 1)},
    )
    pbt = SimpleNamespace(active_block_types=[rt], n_types=1, device=device)
    pkd = pack(pbt)
    assert pkd.source_atom_mapping.tolist() == [[0, 1, 2]]
    for lbl, exp in (("left", [0, 1, -1]), ("right", [0, -1, 2])):
        assert pkd.atom_mapping[pkd.sampler_mapping[lbl], 0, 0].tolist() == exp
    assert pack(pbt) is pkd


def test_new_equivalent_instances_reuse_tensors_without_retaining_old_samplers(
    ubq_pdb, default_database, device, backend, api
):
    pose, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    pbt = pose.packed_block_types

    def ann(cur):
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import _annotate_everything

            _annotate_everything(default_database.chemical, cur, pbt)
        else:
            api.pack.prepare_atom_copy_plan(pbt, cur)

    def ptr(a):
        return (
            a.data_ptr() if backend.framework == "torch" else a.unsafe_buffer_pointer()
        )

    refs, ptrs = [], None
    for _ in range(12):
        cur = (
            get_runtime().dunbrack_sampler(default_database, device=device),
            FixedAAChiSampler(),
        )
        refs.extend(weakref.ref(s) for s in cur)
        ann(cur)
        cached = pbt.mc_fingerprints
        obs = tuple(
            ptr(getattr(cached, n))
            for n in ("atom_mapping", "source_atom_mapping", "source_fingerprint")
        )
        if ptrs is not None:
            assert obs == ptrs
        ptrs = obs
        assert all(len(rt.mc_fingerprints) <= len(cur) for rt in pbt.active_block_types)
        assert all(id(s) in cached.sampler_mapping for s in cur)
        ann(cur)
        assert pbt.mc_fingerprints is cached
    del cur
    gc.collect()
    assert all(r() is None for r in refs)


def test_fingerprint_chemical_identity_and_source_expiry(
    ubq_pdb, default_database, device, residue_ops, samplers
):
    pose2, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    rt = next(
        bt
        for bt in pose2.packed_block_types.active_block_types
        if bt.base_name == "XIL"
    )
    residue_ops.annotate(rt)
    s, chem = samplers[0], default_database.chemical
    ca_t = rt.atoms[rt.atom_to_idx["CA"]].atom_type
    chg = attr.evolve(
        chem,
        atom_types=tuple(
            attr.evolve(at, element="N") if at.name == ca_t else at
            for at in chem.atom_types
        ),
    )
    obs, objs = [], []
    for db in (chem, chg, chem):
        annotate_residue_type_with_sampler_fingerprints(rt, (s,), db)
        cached = rt.mc_fingerprints[s.sampler_name()]
        ats, fps, _ = residue_ops.mainchain(
            rt, s.first_sc_atoms_for_residue_type(rt), db
        )
        assert_array_equal(cached.mc_ats, ats)
        assert cached.fingerprint == tuple(sorted(fps))
        obs.append(cached.fingerprint)
        objs.append(cached)
    assert objs[0] is objs[2] and objs[0] is not objs[1]
    assert obs[0] != obs[1] and obs[0] == obs[2]
    priv = attr.evolve(chem)
    ref = weakref.ref(priv)
    annotate_residue_type_with_sampler_fingerprints(rt, (s,), priv)
    del priv
    gc.collect()
    assert ref() is None


def test_sampler_without_any_buildable_types_needs_no_copy_plan(
    ubq_pdb, default_database, backend, api, device
):
    pose = sampler_ubiquitin(ubq_pdb, device)
    res = backend.dunbrack_tables(default_database)
    emp = res.all_table_indices.iloc[:0].copy() if backend.framework == "torch" else {}
    s = api.pack.DunbrackChiSampler(attr.evolve(res, all_table_indices=emp))
    assert not any(
        s.defines_rotamers_for_residue_type(bt)
        for bt in pose.packed_block_types.active_block_types
    )
    _, r = _build(api, pose, rotamer_task(pose, [s]), default_database)
    assert (
        np.isfinite(to_numpy(r.coords)).all()
        and (to_numpy(r.n_rots_for_block) == 1).all()
    )


_LEU_FPS = tuple(
    AtomFingerprint(*t)
    for t in (
        (0, 0, 0, 7), (1, 0, 0, 6), (2, 0, 0, 6),
        (2, 1, 0, 8), (0, 1, 0, 1), (1, 1, 1, 1),
    )
)  # fmt: skip


def _assert_leucine_fingerprints(leu_rt, non_sc_ats, fingerprints):
    gold = np.array(
        sorted(leu_rt.atom_to_idx[a] for a in ("N", "CA", "C", "HA", "H", "O")),
        np.int32,
    )
    np.testing.assert_equal(gold, non_sc_ats)
    assert fingerprints == _LEU_FPS


@pytest.fixture
def leucine(fresh_default_restype_set, residue_ops):
    rt = fresh_default_restype_set.restype_map["LEU"][0]
    residue_ops.annotate(rt)
    return rt


def test_identify_sidechain_atoms_from_roots(leucine, residue_ops):
    def atoms_fn(*roots):
        return residue_ops.sidechain(leucine, [leucine.atom_to_idx[r] for r in roots])

    sel = atoms_fn("CB")
    for roots in (("CB", "CG", "CB"), ("CG", "CB", "CD1")):
        assert_array_equal(atoms_fn(*roots), sel)
    names = np.array([at.name for at in leucine.atoms])
    assert set(names[sel != 0]) == set(
        "CB HB2 HB3 CG HG CD1 HD11 HD12 HD13 CD2 HD21 HD22 HD23".split()
    )


def test_create_non_sidechain_fingerprint(leucine, residue_ops, default_database):
    sel = residue_ops.sidechain(leucine, [leucine.atom_to_idx["CB"]])
    ids, par = leucine.rotamer_kinforest.id, leucine.rotamer_kinforest.parent.copy()
    par[par < 0] = 0
    par[ids] = ids[par]
    ats, fps, _ = residue_ops.non_sidechain(
        leucine, par, sel, default_database.chemical
    )
    _assert_leucine_fingerprints(leucine, ats, fps)


def test_create_non_sc_fingerprint_smoke(
    fresh_default_restype_set, residue_ops, default_database
):
    for aa in CANONICAL:
        rt = fresh_default_restype_set.restype_map[aa][0]
        residue_ops.annotate(rt)
        residue_ops.mainchain(
            rt, ("HA3" if rt.name == "GLY" else "CB",), default_database.chemical
        )


def test_annotate_rt_w_mainchain_fingerprint(leucine, samplers, default_database):
    dun = samplers[0]
    annotate_residue_type_with_sampler_fingerprints(
        leucine, [dun], default_database.chemical
    )
    assert (
        hasattr(leucine, "mc_fingerprints")
        and dun.sampler_name() in leucine.mc_fingerprints
    )
    mc_fp = leucine.mc_fingerprints[dun.sampler_name()]
    _assert_leucine_fingerprints(leucine, mc_fp.mc_ats, mc_fp.mc_at_fingerprints)
    assert mc_fp.fingerprint == (
        AtomFingerprint(0, 0, 0, 7),
        AtomFingerprint(0, 1, 0, 1),
        AtomFingerprint(1, 0, 0, 6),
        AtomFingerprint(1, 1, 1, 1),
        AtomFingerprint(2, 0, 0, 6),
        AtomFingerprint(2, 1, 0, 8),
    )


def test_single_atom_plp_backbone_preserves_chirality(
    monkeypatch, api, default_database, residue_ops, conformer_execution
):
    from tests.core.io.atomworks import hydrogens_on
    from tmol_core.ligand._polymer_profile import _cap_polymer_profile
    from tmol_core.ligand._preparation import _prepare_polymer_residue
    from tmol_core.ligand._registry import (
        _inject_ligand_preparations,
        _rebuild_canonical_ordering,
    )

    arr = api.atom_array_from_file(
        data_path("atomworks_regressions", "plp_cap_5t4j.cif.zst")
    )
    src = arr[arr.res_name == "PLP"]
    assert "O4A" not in set(src.atom_name)
    prep = _prepare_polymer_residue(
        src,
        _rebuild_canonical_ordering(default_database),
        default_database,
        connection_atoms={"C4A"},
        profile=_cap_polymer_profile(src, "C4A", default_database.chemical),
        conformer_execution=conformer_execution,
        seed=20260909,
    )
    chem = _inject_ligand_preparations(default_database, [prep]).chemical
    rts = api.chemical.ResidueTypeSet.from_database(chem).residue_types
    plp = next(rt for rt in rts if rt.name == "PLP")
    assert plp.properties.polymer.mainchain_atoms == ("C4A",)
    residue_ops.annotate(plp)
    orig = residue_ops.mainchain(plp, (), chem)[1]
    assert len(set(orig)) == plp.n_atoms
    mc_h = hydrogens_on(plp, "C4A")
    assert len(mc_h) == 2
    assert {orig[plp.atom_to_idx[n]].chirality for n in mc_h} == {1, 2}
    with monkeypatch.context() as patch:
        patch.setattr(plp, "ideal_coords", plp.ideal_coords * [-1, 1, 1])
        mir = residue_ops.mainchain(plp, (), chem)[1]
    for a, b in zip(orig, mir):
        assert b.chirality == (
            3 - a.chirality if a.chirality in (1, 2) else a.chirality
        )


def test_merge_fingerprints(
    api, device, default_database, fresh_default_restype_set, samplers, residue_ops
):
    rts, nms = fresh_default_restype_set, CANONICAL.copy()
    nms.insert(nms.index("HIS") + 1, "HIS_D")
    res = [next(rt for rt in rts.residue_types if rt.name == aa) for aa in nms]
    for rt in res:
        residue_ops.annotate(rt)
        annotate_residue_type_with_sampler_fingerprints(
            rt, samplers, default_database.chemical
        )
    pbt = api.PackedBlockTypes.from_restype_list(
        default_database.chemical, rts, res, device=device
    )
    residue_ops.merge(pbt)
    pkd = pbt.mc_fingerprints
    residue_ops.merge(pbt)
    assert pbt.mc_fingerprints is pkd and pkd.atom_mapping.shape == (2, 3, 21, 6)
    dun, fixed = samplers
    assert all(s.sampler_name() in pkd.sampler_mapping for s in samplers)
    mp, src, fps = map(
        to_numpy, (pkd.atom_mapping, pkd.source_atom_mapping, pkd.source_fingerprint)
    )
    ats = {"PRO": ["N", "CA", "HA", "C", "O"], "GLY": ["N", "H", "CA", "C", "O"]}
    for i, orig in enumerate(res):
        exp = ats.get(orig.name, ["N", "H", "CA", "HA", "C", "O"])
        for j, tgt in enumerate(res):
            s = fixed if fixed.defines_rotamers_for_residue_type(tgt) else dun
            dst = mp[pkd.sampler_mapping[s.sampler_name()], fps[i], j]
            for k, (a, b) in enumerate(zip(src[i], dst, strict=True)):
                if a < 0:
                    assert a == b == -1
                elif b < 0:
                    assert b == -1 and exp[k] not in tgt.atom_to_idx
                else:
                    assert orig.atoms[a].name == tgt.atoms[b].name == exp[k]


@pytest.mark.parametrize(
    "fixture",
    [
        "two_atom_residue_1gj2",
        "glycine_ca_conjugate_5wrh",
        "unresolved_frozen_chi_6sm6",
    ],
)
def test_sweep_entry_builds_with_opth(fixture, api, device):
    arr = api.atom_array_from_file(data_path("sweep_regressions", f"{fixture}.cif.zst"))
    ps = api.pose_stack_from_atom_array(
        arr, device=device, prepare_ligands=True, optimize_hydrogens=True
    )
    assert np.isfinite(to_numpy(ps.coords)).all()
