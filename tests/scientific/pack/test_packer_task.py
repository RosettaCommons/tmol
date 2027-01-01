import ctypes
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
import pytest

from tests.scientific.pose import pdb_fragment
from tests.scientific.score import pdb_pose, single_term
from tests.scientific.score.constraints import constrained_pose
from tmol_core.pack.streaming import (
    PACKER_TASK_POSE_TENSORS,
    interaction_graph_chunk_size,
    packing_chunks,
    packing_pose_chunk_size,
)
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy
from . import (
    check_bump_filtered_pack,
    get_packer_sfxn,
    residue_types,
    setup_pose_stack_and_task,
)

# An AIB position offers all 21 canonical choices plus AIB itself.
PADDED = 22


def _stack(api, items, dev):
    return api.PoseStackBuilder.from_poses(items, device=dev)


@pytest.fixture
def poses(api, ubiquitin, device):
    return _stack(api, [ubiquitin(5), ubiquitin(7)], device)


@pytest.fixture
def ragged_poses(api, device, ubiquitin):
    return _stack(api, [ubiquitin(3), ubiquitin(5)], device)


@pytest.fixture
def repack(api, default_database, device):
    sampler = get_runtime().dunbrack_sampler(default_database, device=device)
    score = get_packer_sfxn(default_database, device)

    def make(items):
        stack, task = setup_pose_stack_and_task(items, device, sampler)
        return stack, score, task

    return make


@pytest.fixture
def disulfide_pack(api, disulfide_pdb, device, repack):
    return repack([pdb_fragment(api, disulfide_pdb, device)] * 4)


@pytest.fixture
def internal_fragments(api, backend, ubq_pdb, device):
    return _stack(
        api, [pdb_pose(backend, ubq_pdb, s) for s in ((5, 11), (1, 8))], device
    )


@pytest.fixture(params=["FixedAAChiSampler", "IncludeCurrentSampler"])
def sampler(api, request):
    return getattr(api.pack, request.param)()


def _mask(task, p, b):
    m = np.zeros(task.is_real_block.shape, dtype=bool)
    m[p, b] = True
    return get_runtime().from_numpy(m, device=task.device)


def _offered(pal, pbt, backend, name):
    names = [bt.name for bt in pbt.active_block_types]
    idx = names.index(name)
    cnt, ch, orig = pal.block_types_from_original(pbt, backend.array([[idx]]))
    return idx, cnt, ch, orig, {names[i] for i in ch[0, 0, : cnt[0, 0]].tolist()}


def _ann(poses, s):
    for rt in poses.packed_block_types.active_block_types:
        s.annotate_residue_type(rt)
    s.annotate_packed_block_types(poses.packed_block_types)


def _repack_task(poses, s=None, pal=None):
    t = PackerTask(poses, PackerPalette() if pal is None else pal)
    t.restrict_to_repacking()
    if s is not None:
        t.add_conformer_sampler(s)
    return t


def _allowed(t):
    return to_numpy(t.per_block_is_block_type_allowed)


def _allowed_n3(t, p, b):
    ch = to_numpy(t.per_block_considered_block_types)[p, b, _allowed(t)[p, b]]
    return ch, {t.pbt.active_block_types[i].name3 for i in ch.tolist()}


def _task_layout(task, pal, dev):
    ss = task.conformer_samplers
    assert len(ss) == len(pal.default_conformer_samplers())
    assert all(ss[task.conformer_sampler_index[id(s)]] is s for s in ss)
    for k, sh in (
        ("per_block_n_considered_block_types", (2, 7)),
        ("per_block_considered_block_types", (2, 7, PADDED)),
        ("per_block_is_block_type_allowed", (2, 7, PADDED)),
        ("per_block_orig_block_type", (2, 7)),
        ("restrict_to_repacking_masks", (2, 7, PADDED)),
        ("per_block_conformer_sampler_allowed", (2, 7, len(ss))),
        ("per_block_chi_expansion", (2, 7, PADDED, 4)),
    ):
        f = getattr(task, k)
        assert f.shape == sh and f.device == dev


def _owners_ok(cnt, own, exp, dev):
    assert (
        cnt.device == own.device == dev
        and cnt.shape == (21 * 13,)
        and own.shape == (len(exp),)
    )
    gold = np.zeros(21 * 13, np.int32)
    gold[exp] = 1
    assert_equal(gold, to_numpy(cnt))
    assert_equal(np.array(exp, np.int32), to_numpy(own))


@pytest.mark.jax_only
def test_host_topology_edit_requires_new_task_and_rotamers(api, device):
    from tmol_core.pack.samplers import IncludeCurrentSampler

    pose = api.extended_pose_stack_from_sequences("LAA", device=device)
    tys = np.array(pose.block_type_ind)
    src = pose.replace(block_type_ind=tys)
    task = _repack_task(src, IncludeCurrentSampler())
    fixed = SetPackerTask.from_packer_task(task)
    _, rots = api.pack.build_rotamers(src, fixed)
    tys[...] = api.extended_pose_stack_from_sequences(
        "IAA", device=device
    ).block_type_ind
    for cand in (fixed, task):
        with pytest.raises(ValueError, match="different pose layout"):
            api.pack.build_rotamers(src, cand)
        cand._validate_pose(pose)
    sf = api.ScoreFunction(device=device)
    sf.set_weight(api.ScoreType.fa_elec, 1.0)
    with pytest.raises(ValueError, match="different pose topology"):
        sf.render_rotamer_scoring_module(src, rots)
    sf.render_rotamer_scoring_module(pose, rots)


def test_terminal_palette_keeps_glycine_and_proline_design_choices(pbt, backend):
    """Terminal chemistry agrees despite Gly/Pro's different backbone H counts."""
    pal = PackerPalette()
    for sfx in ("", ":nterm", ":cterm"):
        exp = {f"{b}{sfx}" for b in ("ALA", "GLY", "PRO")}
        for orig in exp:
            assert exp <= _offered(pal, pbt, backend, orig)[4]


@pytest.mark.parametrize("noncanonical_design", [False, True])
def test_noncanonical_palette_offers_aib_and_d_amino_acids(
    pbt, backend, noncanonical_design
):
    """Only noncanonical design offers AIB and crosses L <-> D, in both directions."""
    pal = PackerPalette(noncanonical_design=noncanonical_design)
    for orig, others in (("ALA", {"AIB", "DALA"}), ("DALA", {"AIB", "ALA"})):
        assert (others <= _offered(pal, pbt, backend, orig)[4]) == noncanonical_design


@pytest.mark.parametrize("name", ["ARG", "GLY"])
def test_packer_palette_design_to_canonical_aas(pbt, backend, name):
    _, n_al, bts, orig, _ = _offered(PackerPalette(), pbt, backend, name)
    assert n_al[0, 0] == 21 and bts.shape == orig.shape == (1, 1, PADDED)


def test_packer_task_smoke(poses):
    assert PackerTask(poses, PackerPalette())


def test_residue_level_task_his_restrict_to_repacking_backward_compat(
    ubiquitin, backend
):
    pal, ps = PackerPalette(), ubiquitin()
    pbt = ps.packed_block_types
    idx, his_res = next(
        (i, r)
        for i, r in enumerate(pbt.active_block_types)
        if r.name in ("HIS", "HIS_D")
    )
    assert his_res
    his = tuple(np.argwhere(to_numpy(ps.block_type_ind) == idx)[0])
    task = PackerTask(ps, pal)
    cons = to_numpy(task.per_block_considered_block_types)[his] != -1
    assert cons.sum() == 21 and (_allowed(task)[his] & cons).sum() == 21
    task.restrict_to_repacking()
    assert _allowed(task)[his].sum() == 2
    orig = backend.array([[idx]])
    assert pal.block_types_from_original(pbt, orig)[0][0, 0] == 21
    assert to_numpy(pal.create_restrict_to_repacking_mask(pbt, orig))[0, 0].sum() == 2


def test_packer_task_masked_restrictions(api, ubiquitin, device):
    task = PackerTask(
        _stack(api, [ubiquitin(5), ubiquitin(5)], device), PackerPalette()
    )
    init = _allowed(task).copy()
    task.restrict_to_repacking(_mask(task, 0, 0))
    rep = _allowed(task).copy()
    assert_array_equal(
        rep[0, 0], init[0, 0] & to_numpy(task.restrict_to_repacking_masks)[0, 0]
    )
    assert_array_equal(rep[1], init[1])
    task.restrict_absent_name3s({"ALA"}, _mask(task, 1, 1))
    al = _allowed(task)
    assert_array_equal(al[0], rep[0])
    assert _allowed_n3(task, 1, 1)[1] == {"ALA"} and np.all(al <= rep)


def test_packer_task_ctor(poses, device):
    pal = PackerPalette()
    _task_layout(PackerTask(poses, pal), pal, device)


def test_set_packer_task_ctor(poses, device):
    pal = PackerPalette()
    task = _repack_task(poses, pal=pal)
    st = SetPackerTask.from_packer_task(task)
    _task_layout(st, pal, device)
    for pfx, sz, sfxs in (
        ("cons_bt_", 12 * 21, "pose block which_block_type block_type"),
        ("", 12 * 21, "global_block_ind_for_considered_block_types is_cons_bt_allowed"),
        ("allowed_", 12, "bt_pose bt_block bt_which_block_type bt_block_type cons_bt"),
    ):
        for s in sfxs.split():
            assert getattr(st, pfx + s).shape == (sz,)
    for (p, ch), sz in zip(packing_chunks(poses, st, 1), (5, 7), strict=True):
        ch._validate_pose(p)
        assert isinstance(ch, SetPackerTask) and ch.allowed_bt_pose.shape == (sz,)
        assert not to_numpy(ch.allowed_bt_pose).any()
        assert_array_equal(to_numpy(ch.real_block_block), np.arange(sz))
    task.disable_packing_by_block_mask(_mask(task, 0, 2))
    upd = SetPackerTask.from_packer_task(task)
    al = np.stack([to_numpy(st.allowed_bt_pose), to_numpy(st.allowed_bt_block)])
    exp = al[:, ~np.all(al == [[0], [2]], axis=0)]
    assert_array_equal(
        np.stack([to_numpy(upd.allowed_bt_pose), to_numpy(upd.allowed_bt_block)]), exp
    )
    assert exp.shape[1] == 11


def test_types_only_metal_detection_selects_keep_their_own_palette(pbt, backend):
    pal, names = PackerPalette(), [bt.name for bt in pbt.active_block_types]
    for name in ("ZN_tetrahedral", "CYS_DEP", "TYR_DEP"):
        idx, n_al, bts, _, _ = _offered(pal, pbt, backend, name)
        assert n_al[0, 0] == 1 and bts[0, 0, 0] == idx
    assert not any(
        pbt.active_block_types[names.index(n)].metal_sites
        for n in _offered(pal, pbt, backend, "HOH")[4]
    )


def test_masked_name3_restriction_that_empties_a_block_raises(ubiquitin):
    """A failed restriction leaves all choices intact."""
    task = PackerTask(ubiquitin(5), PackerPalette())
    mask, before = _mask(task, 0, 2), _allowed(task).copy()
    for absent in ({"DA"}, "ALAGLY"):
        with pytest.raises(ValueError, match="pose 0 block 2"):
            task.restrict_absent_name3s(absent, mask)
        assert_array_equal(_allowed(task), before)
    task.restrict_absent_name3s("ALA", mask)
    fixed = ~to_numpy(mask)
    assert_array_equal(_allowed(task)[fixed], before[fixed])
    ch, n3 = _allowed_n3(task, 0, 2)
    assert len(ch) > 0 and n3 == {"ALA"}


def test_masked_name3_restriction_of_a_fixed_block_does_not_raise(ubiquitin):
    """A block that already had no allowed block type is not reported."""
    t = PackerTask(ubiquitin(5), PackerPalette())
    m = _mask(t, 0, 2)
    t.disable_packing_by_block_mask(block_type_mask=m)
    t.restrict_absent_name3s({"DA"}, m)
    assert not bool(t.per_block_is_block_type_allowed[0, 2].any())


def test_invalid_block_masks_leave_the_task_unchanged(backend, ubiquitin):
    t = PackerTask(ubiquitin(5), PackerPalette())
    al = t.per_block_is_block_type_allowed
    for m in (np.ones((1, 5), np.int32), np.ones(5, bool)):
        for v in (m, backend.array(m)):
            with pytest.raises(ValueError, match=r"block_type_mask.*boolean.*\(1, 5\)"):
                t.disable_packing_by_block_mask(block_type_mask=v)
            assert t.per_block_is_block_type_allowed is al


@pytest.mark.parametrize("sampler_class", ["IncludeCurrentSampler", "FallbackSampler"])
def test_current_conformers_reconstruct_ragged_pose_coordinates(
    ragged_poses, api, backend, monkeypatch, sampler_class
):
    poses = ragged_poses
    monkeypatch.setattr(PackerPalette, "default_conformer_samplers", lambda self: [])
    task = _repack_task(poses, getattr(api.pack, sampler_class)())
    _, rots = api.pack.build_rotamers(
        poses, SetPackerTask.from_packer_task(task), poses.packed_block_types.chem_db
    )
    rt = get_runtime()
    backend.assert_close(
        rots.n_rots_for_block, rt.cast(task.is_real_block, rt.idx_dtype)
    )
    for p, b, off in zip(
        rots.pose_for_rot.tolist(),
        rots.block_ind_for_rot.tolist(),
        rots.coord_offset_for_rot.tolist(),
        strict=True,
    ):
        n, st = poses.block_type(p, b).n_atoms, int(poses.block_coord_offset[p, b])
        backend.assert_close(rots.coords[off : off + n], poses.coords[p, st : st + n])


@pytest.mark.parametrize(
    "registration", ["split", "repeat", "all", "defaults", "distinct"]
)
def test_registration_samples_each_enabled_residue_once(
    ragged_poses, api, backend, monkeypatch, registration
):
    poses, s = ragged_poses, api.pack.IncludeCurrentSampler()
    defs = [s, s] if registration == "defaults" else []
    monkeypatch.setattr(PackerPalette, "default_conformer_samplers", lambda self: defs)
    task = _repack_task(poses)
    first, second = _mask(task, 0, slice(2)), _mask(task, 1, slice(1, 4))
    if registration != "defaults":
        task.add_conformer_sampler_by_block_mask(s, block_type_mask=first)
        if registration == "all":
            task.add_conformer_sampler(s)
        elif registration == "distinct":
            other = api.pack.IncludeCurrentSampler()
            assert other == s and other is not s
            task.add_conformer_sampler_by_block_mask(other, second)
        else:
            task.add_conformer_sampler_by_block_mask(s, second)
            if registration == "repeat":
                task.add_conformer_sampler_by_block_mask(s, second)

    fin, rt = SetPackerTask.from_packer_task(task), get_runtime()
    cnt = rt.zeros(first.shape, dtype=rt.idx_dtype, device=poses.device)
    for cur in fin.conformer_samplers:
        _, rows, _ = cur.create_samples_for_poses(poses, fin)
        pos = (fin.cons_bt_pose[rows], fin.cons_bt_block[rows])
        cnt = rt.scatter_add(cnt, pos, backend.xp.ones_like(rows, dtype=cnt.dtype))
    exp = task.is_real_block if registration in ("defaults", "all") else first | second
    backend.assert_close(cnt, rt.cast(exp, rt.idx_dtype))
    assert len(task.conformer_samplers) == (2 if registration == "distinct" else 1)
    assert defs == ([s, s] if registration == "defaults" else [])
    if registration != "distinct":
        ptr = (
            task.per_block_conformer_sampler_allowed.data_ptr()
            if backend.framework == "torch"
            else None
        )
        task.disable_sampler_by_block_mask(s, first)
        task.add_conformer_sampler_by_block_mask(s, first)
        task.add_conformer_sampler(s)
        if ptr is not None:
            assert task.per_block_conformer_sampler_allowed.data_ptr() == ptr
        assert (
            len(task.conformer_samplers) == 1
            and to_numpy(task.per_block_conformer_sampler_allowed).all()
        )


@pytest.mark.parametrize("kind", ["opth", "na", "dunbrack"])
@pytest.mark.parametrize("before_adding_sampler", [False, True])
def test_task_limits_apply_when_a_sampler_is_reused(
    kind,
    before_adding_sampler,
    ubiquitin,
    rna_pdb,
    default_database,
    api,
    backend,
    device,
):
    pose = backend.canonical_pdb_pose(rna_pdb) if kind == "na" else ubiquitin(12)
    s = {
        "opth": lambda: api.pack.OptHSampler(flip_NHQ=False),
        "na": lambda: backend.na_sampler(default_database),
        "dunbrack": lambda: get_runtime().dunbrack_sampler(
            default_database, device=device
        ),
    }[kind]()
    _ann(pose, s)

    def prepare(limit):
        t = _repack_task(pose)
        if before_adding_sampler:
            t.set_chi_sample_budget(limit, limit)
        t.add_conformer_sampler(s)
        if not before_adding_sampler:
            t.set_chi_sample_budget(limit, limit)
        c = SetPackerTask.from_packer_task(t)
        t.set_chi_sample_budget(3000, 3000)
        assert c.chi_sample_budget == (limit, limit)
        assert t.conformer_samplers[t.conformer_sampler_index[id(s)]] is s
        return c

    sample_fn = s.create_samples_for_poses if kind == "opth" else s.sample_chi_for_poses
    before = sample_fn(pose, prepare(3000))[0]
    if kind == "dunbrack":
        c1 = prepare(1)
        with pytest.raises(backend.native_error, match="Sampling budget"):
            sample_fn(pose, c1)
    else:
        lim = 2 if kind == "na" else 1
        bnd = sample_fn(pose, prepare(lim))[0]
        assert (
            int(bnd.max()) <= lim
            and bool((before > bnd).any())
            and s.chi_sample_limit == 1000
        )
    backend.assert_close(sample_fn(pose, prepare(3000))[0], before)


def test_budget_setter_rejects_noninteger_limits_without_partial_update(ubiquitin):
    t = PackerTask(ubiquitin(2), PackerPalette())
    t.set_chi_sample_budget(10, 20)
    for bad in (True, 2.5, 0, -1, "10"):
        with pytest.raises(ValueError, match="positive integers"):
            t.set_chi_sample_budget(bad, 20)
        assert t.chi_sample_budget == (10, 20)


@pytest.mark.parametrize("kind", ["samplers", "design"])
def test_combined_task_limit_is_checked_before_merging(
    kind, ubiquitin, default_database, backend, api, monkeypatch
):
    from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler

    pose = ubiquitin(2)
    if kind == "samplers":
        t = _repack_task(pose, IncludeCurrentSampler())
        t.add_conformer_sampler(IncludeCurrentSampler())
    else:
        t = PackerTask(pose, PackerPalette())
        t.restrict_absent_name3s(["ALA", "GLY"])
        t.add_conformer_sampler(FixedAAChiSampler())
    t.set_chi_sample_budget(1, 1)

    c = SetPackerTask.from_packer_task(t)
    with monkeypatch.context() as sc:
        backend.forbid_conformer_merge(sc)
        with pytest.raises(ValueError, match="combined rotamers at pose 0 block 0"):
            api.pack.build_rotamers(pose, c, default_database.chemical)
    t.set_chi_sample_budget(1, 6)
    _, rots = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(t), default_database.chemical
    )
    assert (
        np.isfinite(to_numpy(rots.coords)).all()
        and 1 < int(rots.n_rots_for_block.max()) <= 6
    )


def test_interaction_graph_chunk_size_is_backend_specific(backend, device):
    assert interaction_graph_chunk_size(get_runtime().device_kind(device)) == (
        32 if backend.requested_device == "cuda" else 16
    )


@pytest.mark.parametrize("n_blocks,expected", [(256, 25), (257, 10), (1025, 10)])
def test_default_packing_chunk_size_tiers(
    n_blocks, expected, device, backend, monkeypatch
):
    monkeypatch.delenv("TMOL_PACK_MAX_POSES_PER_CHUNK", raising=False)
    pose = SimpleNamespace(n_poses=100, max_n_blocks=n_blocks, device=device)
    if backend.requested_device == "cuda":
        monkeypatch.setattr(
            get_runtime(), "available_cuda_memory", lambda dev: 256 * 1024**3
        )
        expected = 64 if n_blocks == 256 else expected
    assert packing_pose_chunk_size(pose) == expected


@pytest.mark.parametrize("configured", ["0", "-1", "not-an-int"])
def test_packing_chunk_size_rejects_invalid_override(configured, monkeypatch, device):
    monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", configured)
    with pytest.raises(ValueError, match="must be a positive integer"):
        packing_pose_chunk_size(
            SimpleNamespace(n_poses=1, max_n_blocks=20, device=device)
        )


@pytest.mark.parametrize("chunk_size", [8, 16])
def test_pack_rotamers(backend, ubiquitin, repack, chunk_size):
    check_bump_filtered_pack(
        backend, *repack([ubiquitin(76)] * 4), chunk_size=chunk_size
    )


@pytest.mark.parametrize("empty_ig", [False, True])
def test_pack_rotamers_disulfide(
    backend, api, default_database, device, disulfide_pack, empty_ig
):
    pose, sf, task = disulfide_pack
    if empty_ig:
        sf = single_term(api, default_database, device, "constraint")
    check_bump_filtered_pack(backend, pose, sf, task)


def test_pack_rotamers_w_cst(
    backend, api, ubiquitin, repack, default_database, device, monkeypatch
):
    pose, _, task = repack([ubiquitin(76)] * 4)
    task = SetPackerTask.from_packer_task(task)
    pose, _ = api.pack.build_rotamers(pose, task, pose.packed_block_types.chem_db)
    sf = single_term(api, default_database, device, "constraint")
    pose = constrained_pose(backend, pose, sf, packing=True)
    monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", "2")
    packed = api.pack_rotamers(pose, sf, task)
    exp, act = pose.constraint_set, packed.constraint_set
    assert (
        packed.n_poses == 4
        and act is not None
        and act.constraint_functions == exp.constraint_functions
    )
    for sfx in "function_inds atoms params num_unique_blocks unique_blocks".split():
        backend.assert_close(
            getattr(act, f"constraint_{sfx}"), getattr(exp, f"constraint_{sfx}")
        )
    assert np.isfinite(to_numpy(packed.coords)).all()


def test_pack_rotamers_pose_chunks_preserve_pose_order_and_task(
    backend, api, ubiquitin, repack, monkeypatch
):
    pose = ubiquitin(20)
    stack, sf, task = repack([pose.replace(coords=pose.coords + i) for i in range(4)])
    task.disable_packing_by_block_mask(_mask(task, 2, 1))
    first, (second, sliced) = packing_chunks(stack, task, 2)
    assert first[0].n_poses == second.n_poses == 2
    sliced._validate_pose(second)
    assert_array_equal(to_numpy(second.coords), to_numpy(stack.coords)[2:])
    if backend.framework == "torch":
        assert (
            second.coords.untyped_storage().data_ptr()
            == stack.coords.untyped_storage().data_ptr()
        )
    for name in PACKER_TASK_POSE_TENSORS:
        backend.assert_close(getattr(sliced, name), getattr(task, name)[2:])

    def pack(limit):
        monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", str(limit))
        return api.pack_rotamers(stack, sf, task, seed=11723)

    whole, chunked = pack(100), pack(2)
    backend.assert_close(whole.block_type_ind, chunked.block_type_ind)
    assert whole.coords.shape == chunked.coords.shape
    ca = pose.block_type(0, 0).atom_to_idx["CA"]
    assert_allclose(
        to_numpy(chunked.coords[:, ca]), to_numpy(stack.coords[:, ca]), atol=1e-4
    )
    assert np.isfinite(to_numpy(chunked.coords)).all()


def test_seeded_packing_is_reproducible(backend, api, ubiquitin, repack, biotite_1ubq):
    args, packed = repack([ubiquitin(40)]), []
    for c_seed in (1, 2):
        ctypes.CDLL(None).srand(c_seed)
        packed.append(to_numpy(api.pack_rotamers(*args, seed=11).coords))
        api.pack_rotamers(*args)
    assert_allclose(*packed, rtol=1.3e-6, atol=1e-5, equal_nan=True)
    if backend.framework == "torch":
        rng = backend.module.random
        state = rng.get_rng_state()
        api.pose_stack_from_atom_array(
            biotite_1ubq[~biotite_1ubq.hetero],
            device=backend.device,
            optimize_hydrogens=True,
            packer_seed=0,
        )
        assert backend.module.equal(rng.get_rng_state(), state)


@pytest.mark.parametrize("lengths", [[76] * 10, list(range(20, 40))])
def test_pack_rotamers_expanded(api, ubiquitin, repack, lengths):
    stack, sf, task = repack([ubiquitin(n) for n in lengths])
    task.or_expand_chi(1)
    packed = api.pack_rotamers(stack, sf, task, seed=11)
    assert_array_equal(to_numpy(packed.block_type_ind), to_numpy(stack.block_type_ind))
    assert np.isfinite(to_numpy(packed.coords)[to_numpy(packed.real_atoms)]).all()


def test_annotate_residue_type_smoke(sampler, api, default_database):
    (ala,) = residue_types(api, default_database.chemical, {"ALA"})
    sampler.annotate_residue_type(ala)


def test_annotate_packed_block_types_smoke(sampler, api, default_database, device):
    chem = default_database.chemical
    types = residue_types(api, chem, {"ALA", "GLY", "TYR"})
    rts = api.chemical.ResidueTypeSet.from_restype_list(chem, types)
    for rt in types:
        sampler.annotate_residue_type(rt)
    sampler.annotate_packed_block_types(
        api.PackedBlockTypes.from_restype_list(chem, rts, types, device=device)
    )


def test_fixed_aa_residue_types(api, default_database):
    """Residues with no heavy chi get one conformer, built from CA's branches."""
    exp = {
        "ALA": ("CB",),
        "DALA": ("CB",),
        "GLY": ("HA2", "HA3"),
        "AIB": ("CB1", "CB2"),
    }
    rts = {
        rt.name: rt
        for rt in residue_types(api, default_database.chemical, {*exp, "SER"})
    }
    s = api.pack.FixedAAChiSampler()
    assert not s.defines_rotamers_for_residue_type(rts["SER"])
    for name, sc in exp.items():
        assert s.defines_rotamers_for_residue_type(rts[name])
        assert s.first_sc_atoms_for_residue_type(rts[name]) == sc


def test_chi_sampler_smoke(api, internal_fragments, device):
    poses, s = internal_fragments, api.pack.FixedAAChiSampler()
    task = _repack_task(poses, s)
    _ann(poses, s)
    cnt, own, atoms, angs = s.sample_chi_for_poses(
        poses, SetPackerTask.from_packer_task(task)
    )
    assert atoms.shape == angs.shape == (1, 1) and atoms.device == angs.device == device
    names = [bt.name for bt in poses.packed_block_types.active_block_types]
    cons = task.per_block_considered_block_types[0, 4].tolist()
    _owners_ok(cnt, own, [4 * 21 + cons.index(names.index("GLY"))], device)


def test_include_current_sampler_smoke(api, internal_fragments, device):
    poses, s = internal_fragments, api.pack.IncludeCurrentSampler()
    task = _repack_task(poses, s)
    dis = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3), (1, 5)]
    task.disable_packing_by_block_mask(_mask(task, *zip(*dis, strict=True)))
    conc = SetPackerTask.from_packer_task(task)
    _ann(poses, s)
    cnt, own, opts = s.create_samples_for_poses(poses, conc)
    assert opts == {"copy_input_coordinates": True}
    cons, cur = to_numpy(conc.per_block_considered_block_types), to_numpy(
        poses.block_type_ind64
    )
    exp = [
        (p * 6 + r) * 21 + cons[p, r].tolist().index(cur[p, r])
        for p, length in enumerate((6, 7))
        for r in range(length)
        if (p, r) not in dis
    ]
    _owners_ok(cnt, own, exp, device)
