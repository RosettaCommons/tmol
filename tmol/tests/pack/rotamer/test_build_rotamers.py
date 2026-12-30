import gc
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

import attr
import numpy
from numpy.testing import assert_almost_equal, assert_array_equal, assert_equal
import pytest
import torch
from torch.testing import assert_close

from tests.scientific.pack.groups import group_pose, group_task, linked_pose
from tests.scientific.pose import pdb_fragment
import tmol
from tmol import PackedBlockTypes, PackerPalette, PackerTask, PoseStackBuilder
from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op, _inverse_kin
from tmol.pack import (
    DunbrackChiSampler,
    FixedAAChiSampler,
    SetPackerTask,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol.pack.rotamer import _build_rotamers as br, _samplers as sm
from tmol.pack.rotamer._samplers import (
    ConjugatedChiSampler,
    IncludeCurrentSampler,
    NaChiRotamerSampler,
)
from tmol.tests.data import no_termini_pose_stack_from_pdb
from tmol_core.array import exclusive_cumsum
from tmol_core.pack import fingerprint as fp_mod
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.relax import default_relax_task_operation
from tmol_core.runtime import backend_for_array

_FOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")
_BB_ATOMS = ("N", "H", "CA", "HA", "C", "O")
_F32, _I32, _I64 = torch.float32, torch.int32, torch.int64
_dof_copy = sm._create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler


def _fragment(pdb, dev, n):
    return pdb_fragment(tmol, pdb, dev, n)


def _dunbrack(db, dev):
    return create_dunbrack_sampler_from_database(db, device=dev)


def _int32_tensor(arr, dev):
    return torch.tensor(arr, dtype=_I32, device=dev)


def _repack(poses, *samplers, to_set=True, default_pal=False):
    task = PackerTask(poses) if default_pal else PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    for s in samplers:
        task.add_conformer_sampler(s)
    return SetPackerTask.from_packer_task(task) if to_set else task


def _annotate(pbt, samplers, chem, rts=None, *, all_=False):
    if all_:
        br._annotate_everything(chem, samplers, pbt)
        return
    for rt in pbt.active_block_types if rts is None else rts:
        br._annotate_restype(rt, samplers, chem)
    br._annotate_packed_block_types(pbt)


def _fresh_pbt(src, dev):
    return PackedBlockTypes.from_restype_list(
        src.chem_db, src.restype_set, src.active_block_types, device=dev
    )


def _grad_pose(pose):
    return attr.evolve(pose, coords=pose.coords.detach().clone().requires_grad_(True))


def _cuda_or_skip(reason):
    if not torch.cuda.is_available():
        pytest.skip(reason)
    return torch.device("cuda", torch.cuda.current_device())


def _first_group_kf(pose, sampler):
    grp, _, _ = sampler.group_conformers(pose)[0]
    bt = tuple(pose.block_type_ind[grp.pose, list(grp.blocks)].tolist())
    rk, _ = sampler._group_kinforest(pose, grp, block_type_tuple=bt)
    return (bt, grp.links), rk


def _group_dev_kf(pose, sampler, dev):
    key, rk = _first_group_kf(pose, sampler)
    return ConjugatedChiSampler._group_device_kinforest(
        pose.packed_block_types, key, rk, dev
    )


def _assert_frame_mut(ubq_pdb, db, dev, *, inplace):
    pose = _fragment(ubq_pdb, dev, 4)
    st = _repack(pose, _dunbrack(db, dev), default_pal=True)
    pbt, chem = pose.packed_block_types, db.chemical
    orig_cache = br._ROTAMER_KINFOREST_DEVICE_TABLES
    br._ROTAMER_KINFOREST_DEVICE_TABLES = type(orig_cache)(capacity=32)
    rk = None
    try:
        orig = build_rotamers(pose, st, chem)[1].coords.clone()
        rk, bid = pbt.rotamer_kinforest, int(pose.block_type_ind[0, 0])
        orig_fx, orig_fz = rk.frame_x[bid, 0], rk.frame_z[bid, 0]
        if inplace:
            rk.frame_x[bid, 0], rk.frame_z[bid, 0] = orig_fz, orig_fx
            chg = rk
        else:
            fx, fz = rk.frame_x.copy(), rk.frame_z.copy()
            fx[bid, 0], fz[bid, 0] = fz[bid, 0], fx[bid, 0]
            chg = pbt.rotamer_kinforest = attr.evolve(rk, frame_x=fx, frame_z=fz)
        warm = build_rotamers(pose, st, chem)[1].coords.clone()
        pbt.rotamer_kinforest = attr.evolve(chg, id=chg.id.copy())
        cold = build_rotamers(pose, st, chem)[1].coords.clone()
        assert float((orig - warm).abs().max()) > 1.0 and torch.equal(warm, cold)
    finally:
        if rk is not None:
            if inplace:
                rk.frame_x[bid, 0], rk.frame_z[bid, 0] = orig_fx, orig_fz
            pbt.rotamer_kinforest = rk
        br._ROTAMER_KINFOREST_DEVICE_TABLES = orig_cache
    assert torch.equal(build_rotamers(pose, st, chem)[1].coords, orig)


def test_measure_pose_dofs(default_database, ubq_pdb, torch_device, dun_sampler):
    """Create single residue kinforests for the original pose and refold."""
    poses = _fragment(ubq_pdb, torch_device, 76)
    pbt = poses.packed_block_types
    _annotate(pbt, (dun_sampler, FixedAAChiSampler()), default_database.chemical)
    kf, dofs = br._measure_pose_dofs(poses)
    bti = poses.block_type_ind.view(-1).cpu().numpy()
    nat = pbt.n_atoms[poses.block_type_ind64.view(-1)].to(_I32)
    off = poses.block_coord_offset64.view(-1).cpu().numpy()
    scans = br._construct_scans_for_conformers(pbt, bti, nat, off)
    rc = br._calculate_rotamer_coords(pbt, poses.max_n_pose_atoms, kf, *scans, dofs)
    assert_close(rc, poses.coords.view(-1, 3))


def test_inv_kin_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    chem, p = default_database.chemical, _fragment(ubq_pdb, torch_device, 4)
    rs = p.packed_block_types.restype_set
    leu, met = rs.restype_map["LEU"][0], rs.restype_map["MET"][0]
    pbt = PackedBlockTypes.from_restype_list(chem, rs, [leu, met], device=torch_device)
    _annotate(pbt, (dun_sampler, FixedAAChiSampler()), chem, (leu, met))

    def kf_cols(rk):
        cols = (
            (-1, rk.id),
            (0, rk.doftype),
            *((0, getattr(rk, f) + 1) for f in _FOREST_FIELDS[2:]),
        )
        return tuple(
            _int32_tensor(numpy.concatenate(([v], a)), torch_device) for v, a in cols
        )

    mid, mdt, mpar, mfx, mfy, mfz = kf_cols(met.rotamer_kinforest)

    def z(sh):
        return torch.zeros(sh, dtype=_F32, device=torch_device)

    coords = torch.cat((z((1, 3)), p.coords[0, mid[1:].to(_I64)]))
    d_orig = _inverse_kin(coords, mpar, mfx, mfy, mfz, mdt)
    lrk = leu.rotamer_kinforest
    d_new = torch.cat(
        (z((1, 9)), torch.tensor(lrk.dofs_ideal, dtype=_F32, device=torch_device))
    )
    fp = pbt.mc_fingerprints
    di, mfp = fp.sampler_mapping[dun_sampler.sampler_name()], fp.source_fingerprint[1]
    for i in range(fp.atom_mapping.shape[3]):
        la, ma = fp.atom_mapping[di, mfp, 0, i], fp.source_atom_mapping[1, i]
        if la >= 0 and ma >= 0:
            d_new[lrk.kinforest_idx[la] + 1] = d_orig[
                met.rotamer_kinforest.kinforest_idx[ma] + 1
            ]
    for name, deg in (("CB", 180), ("CG", -60)):
        d_new[lrk.kinforest_idx[leu.atom_to_idx[name]] + 1, 3] = numpy.radians(deg)

    def _p(arr, dev=torch_device):
        return torch.nn.Parameter(
            arr if torch.is_tensor(arr) else _int32_tensor(arr, dev),
            requires_grad=False,
        )

    nc = _forward_with_ht_op(
        d_new,
        _p(lrk.nodes),
        _p(lrk.scans),
        _p(lrk.gens, None),
        _p(torch.stack(kf_cols(lrk), dim=1)),
    )[0]
    assert nc.shape == (leu.n_atoms + 1, 3)
    reord = z((leu.n_atoms, 3))
    reord[lrk.id] = nc[1:]
    for at in _BB_ATOMS:
        assert (
            torch.norm(p.coords[0, met.atom_to_idx[at]] - reord[leu.atom_to_idx[at]])
            < 1e-5
        )


@pytest.mark.parametrize("lengths", [(25,), (11, 76)], ids=["single", "padded"])
def test_measure_original_dofs(
    lengths, default_database, ubq_pdb, torch_device, dun_sampler
):
    """Refold every real atom with the original pose offsets and compact scan offsets."""
    frags = [_fragment(ubq_pdb, torch_device, n) for n in lengths]
    poses = (
        frags[0]
        if len(frags) == 1
        else PoseStackBuilder.from_poses(frags, device=torch_device)
    )
    task = _repack(poses, dun_sampler, FixedAAChiSampler(), to_set=len(frags) > 1)
    pbt = poses.packed_block_types
    _annotate(pbt, tuple(task.conformer_samplers), default_database.chemical)
    real = poses.block_type_ind != -1
    types = poses.block_type_ind[real]
    nat, tnp = pbt.n_atoms[types.long()], types.cpu().numpy()
    starts = (
        torch.arange(poses.n_poses, device=poses.device)[:, None]
        * poses.max_n_pose_atoms
    )
    offs = (poses.block_coord_offset64 + starts)[real]
    kf = br._construct_kinforest_for_conformers(
        pbt, tnp, nat.sum().item(), nat, offs.cpu().numpy(), torch_device
    )
    coords = poses.coords.view(-1, 3)
    dofs = br._measure_dofs_from_orig_coords(
        coords if len(frags) == 1 else coords.flatten(), kf
    )
    nodes, scans, gens = br._construct_scans_for_conformers(
        pbt, tnp, nat, exclusive_cumsum(nat).long().cpu().numpy()
    )
    stk = torch.stack(tuple(getattr(kf, f) for f in _FOREST_FIELDS), dim=1)
    ref = _forward_with_ht_op(
        dofs,
        _int32_tensor(nodes, torch_device),
        _int32_tensor(scans, torch_device),
        _int32_tensor(gens, "cpu"),
        stk,
    )[0]
    ids = kf.id[1:].long()
    exp = torch.repeat_interleave(offs - exclusive_cumsum(nat), nat.long())
    assert_close(ids.sort().values, exp + torch.arange(len(ids), device=poses.device))
    assert_almost_equal(coords[ids].cpu().numpy(), ref[1:].cpu().numpy(), decimal=5)


@pytest.fixture
def backbone_copy_plan(default_database, ubq_pdb, torch_device, dun_sampler):
    """Two LEU conformers per residue in a jagged batch of nonterminal residues."""
    ps = [
        no_termini_pose_stack_from_pdb(
            ubq_pdb, torch_device, residue_start=1, residue_end=e
        )
        for e in (3, 4)
    ]
    poses = PoseStackBuilder.from_poses(ps, device=torch_device)
    task = PackerTask(poses, PackerPalette())
    task.restrict_absent_name3s({"LEU"})
    for s in (dun_sampler, FixedAAChiSampler()):
        task.add_conformer_sampler(s)
    task = SetPackerTask.from_packer_task(task)
    pbt = poses.packed_block_types
    names = [bt.name for bt in pbt.active_block_types]
    assert "LEU" in names
    li = names.index("LEU")
    _annotate(pbt, tuple(task.conformer_samplers), default_database.chemical, all_=True)
    lg = torch.nonzero(
        (task.cons_bt_block_type == li) & task.is_cons_bt_allowed, as_tuple=True
    )[0]
    assert lg.numel() == 5
    gfr = lg.repeat_interleave(2)
    idx = torch.arange(10, dtype=_I64, device=torch_device)
    cnt = torch.zeros_like(task.cons_bt_block_type, dtype=_I32)
    cnt[lg] = 2
    args = dict(
        poses=poses,
        task=task,
        sampler_name=dun_sampler.sampler_name(),
        gbt_for_rot=gfr,
        block_type_ind_for_rot=torch.full_like(idx, li),
        conf_inds_for_sampler=idx,
        sampler_n_rots_for_gbt=cnt,
        sampler_gbt_for_rotamer=gfr.int(),
        n_dof_atoms_offset_for_rot=idx * 19,
    )

    def bb(bt):
        return [
            bt.rotamer_kinforest.kinforest_idx[bt.atom_to_idx[n]] for n in _BB_ATOMS
        ]

    dst = numpy.array(bb(pbt.active_block_types[li]), dtype=numpy.int64)
    dst_g = dst + numpy.arange(10)[:, None] * 19 + 1
    srcs = [poses.block_type(i, j) for i, sz in enumerate((2, 3)) for j in range(sz)]
    offs = numpy.cumsum([0] + [bt.n_atoms for bt in srcs[:-1]])
    src_g = numpy.repeat(
        numpy.array([bb(bt) for bt in srcs], dtype=numpy.int64) + offs[:, None] + 1,
        2,
        axis=0,
    )
    return args, dst_g, src_g


def check_backbone_copy_plan(plan):
    args, dg, sg = plan
    dst, src = _dof_copy(**args)
    assert_equal(dg.ravel(), dst.cpu().numpy())
    assert_equal(sg.ravel(), src.cpu().numpy())
    return dst, src


def test_create_dof_inds_to_copy_from_orig_to_rotamers(backbone_copy_plan):
    check_backbone_copy_plan(backbone_copy_plan)


@pytest.mark.parametrize("selected", [[9, 0, 5, 2, 7], list(range(9, -1, -1))])
def test_selected_order_matches_named_backbone_atom_oracle(
    selected, backbone_copy_plan, torch_device, monkeypatch
):
    full = check_backbone_copy_plan(backbone_copy_plan)
    args, _, _ = backbone_copy_plan
    sel = torch.tensor(selected, dtype=_I64, device=torch_device)
    rows = args["gbt_for_rot"][sel]
    args.update(
        conf_inds_for_sampler=sel,
        sampler_gbt_for_rotamer=rows.int(),
        sampler_n_rots_for_gbt=torch.bincount(
            rows, minlength=len(args["sampler_n_rots_for_gbt"])
        ).int(),
    )

    def host_copy(*_a, **_kw):
        raise AssertionError("DOF-copy indexing must stay on the tensor device")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "cpu", host_copy)
        res = _dof_copy(**args)
    for act, all_r in zip(res, full, strict=True):
        assert_close(act, all_r.reshape(10, 6)[sel].reshape(-1), rtol=0, atol=0)
    pbt = args["poses"].packed_block_types
    _, kfo = br._chi4_and_kfo_device_tables(pbt, torch_device)
    assert kfo is br._kinforest_device_indices(pbt, torch_device)


def test_empty_selection_needs_no_pose_annotations(torch_device):
    e = torch.empty(0, dtype=_I64, device=torch_device)
    dst, src = _dof_copy(None, None, "unused", e, e, e, e.int(), e.int(), e)
    assert dst is e and src is e


def test_no_retained_regions_produce_an_empty_plan(torch_device):
    fp = SimpleNamespace(atom_mapping=torch.empty(0, 0, 1, 0))
    pose = SimpleNamespace(packed_block_types=SimpleNamespace(mc_fingerprints=fp))
    r = torch.zeros(1, dtype=_I64, device=torch_device)
    dst, src = _dof_copy(pose, None, "unused", r, r, r, r.int(), r.int(), r)
    assert dst.numel() == src.numel() == 0 and dst.device == src.device == torch_device


def test_create_dof_inds_to_copy_from_orig_to_rotamers2(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    poses = PoseStackBuilder.from_poses(
        [_fragment(ubq_pdb, torch_device, 6)] * 3, device=torch_device
    )
    task = _repack(poses, dun_sampler, FixedAAChiSampler())
    pbt = poses.packed_block_types
    _annotate(pbt, tuple(task.conformer_samplers), default_database.chemical, all_=True)
    gfr = task.allowed_cons_bt.repeat_interleave(2)
    bfr = task.cons_bt_block_type[gfr]
    assert gfr.numel() == 36
    nr = torch.zeros_like(task.cons_bt_block_type, dtype=_I32)
    nr[task.allowed_cons_bt] = 2
    dst, src = _dof_copy(
        poses,
        task,
        dun_sampler.sampler_name(),
        gfr,
        bfr,
        torch.arange(36, dtype=_I64, device=torch_device),
        nr,
        gfr.to(_I32),
        exclusive_cumsum(pbt.n_atoms[bfr]),
    )
    sn, dn = src.cpu().numpy(), dst.cpu().numpy()
    assert sn.shape[0] == dn.shape[0] and sn.shape[0] % 3 == 0
    na = torch.sum(pbt.n_atoms[poses.block_type_ind[0].to(_I64)]).item()
    nra = torch.sum(pbt.n_atoms[bfr[:12]]).item()
    sc, dc = numpy.split(sn, 3), numpy.split(dn, 3)
    for k in (1, 2):
        assert_equal(sc[0] - 1, sc[k] - 1 - k * na)
        assert_equal(dc[0] - 1, dc[k] - 1 - k * nra)


@pytest.fixture
def repeated_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    """Assemble the six identical forests independently of build_rotamers."""
    poses = PoseStackBuilder.from_poses(
        [_fragment(ubq_pdb, torch_device, 76)] * 6, device=torch_device
    )
    task = _repack(poses, dun_sampler, FixedAAChiSampler())
    samplers, pbt = tuple(task.conformer_samplers), poses.packed_block_types
    _annotate(pbt, samplers, default_database.chemical, all_=True)
    samples = [s.create_samples_for_poses(poses, task) for s in samplers]
    _, _, owners, built, inds = br._merge_conformer_samples(samples)
    owners = owners.long()
    types = task.cons_bt_block_type[owners].long()
    cnts = pbt.n_atoms[types]
    starts, tot = exclusive_cumsum(cnts.long(), return_totals=True)
    tot, offs, ht = tot.item(), starts.cpu().numpy(), types.int().cpu().numpy()
    kf = br._construct_kinforest_for_conformers(
        pbt, ht, tot, cnts.int(), offs, pbt.device
    )
    assert kf is not None
    scans = br._construct_scans_for_conformers(pbt, ht, cnts, offs)
    okf, odofs = br._measure_pose_dofs(poses)
    dofs = torch.zeros((tot + 1, 9), dtype=_F32, device=pbt.device)
    dofs[1:] = pbt.rotamer_kinforest.dofs_ideal[types][pbt.atom_is_real[types] != 0]
    pre = (poses, task, okf, odofs, owners, types, starts)
    for i, s in enumerate(samplers):
        s.fill_dofs_for_samples(*pre, built[i], inds[i], *samples[i], dofs)
    return SimpleNamespace(
        poses=poses, task=task, owners=owners, forest=kf, scans=scans, dofs=dofs
    )


def test_create_dofs_for_many_rotamers(repeated_rotamers):
    dofs = repeated_rotamers.dofs[1:].cpu().numpy()
    assert len(dofs) % repeated_rotamers.poses.n_poses == 0
    first, *copies = numpy.split(dofs, repeated_rotamers.poses.n_poses)
    for c in copies:
        assert_almost_equal(first, c, decimal=5)


def test_rotamer_coordinates_and_origins(repeated_rotamers):
    b = repeated_rotamers
    tot = len(b.dofs) - 1
    coords = br._calculate_rotamer_coords(
        b.poses.packed_block_types, tot, b.forest, *b.scans, b.dofs
    )
    cnts, starts, per_b, offs, ps, blks = br._get_rotamer_origin_data(b.task, b.owners)
    assert (
        coords is not None and coords.shape == (tot, 3) and torch.isfinite(coords).all()
    )
    assert_close(ps.long(), b.task.cons_bt_pose[b.owners].long())
    assert_close(blks.long(), b.task.cons_bt_block[b.owners].long())
    assert_close(cnts, per_b.sum(1).to(cnts.dtype))
    assert_close(starts, exclusive_cumsum(cnts))
    assert_close(offs.flatten(), exclusive_cumsum(per_b.flatten()))


def test_conjugated_sampler_fingerprint_cache_reuse(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    chem = default_database.chemical
    pbt = _fragment(ubq_pdb, torch_device, 12).packed_block_types
    samplers = (dun_sampler, ConjugatedChiSampler(library_sampler=dun_sampler))
    _annotate(pbt, samplers, chem, all_=True)
    fp0 = pbt.mc_fingerprints
    assert (
        fp_mod._packing_annotation_key(
            chem, samplers, (type(dun_sampler), ConjugatedChiSampler)
        )
        is not None
    )
    _annotate(pbt, samplers, chem, all_=True)
    assert pbt.mc_fingerprints is fp0


def test_device_conformer_layout_matches_host(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    poses = _fragment(ubq_pdb, torch_device, 20)
    pbt = poses.packed_block_types
    _annotate(pbt, (dun_sampler,), default_database.chemical, all_=True)
    nat_bt = numpy.asarray(
        [rt.n_atoms for rt in pbt.active_block_types], dtype=numpy.int32
    )
    base = poses.block_type_ind.reshape(-1).cpu().numpy().astype(numpy.int64)
    fields = ("n_atoms", "offsets", "forest", "nodes", "scans", "gens", "ideal_indices")
    for raw in (numpy.empty((0,), dtype=numpy.int64), base, numpy.tile(base, 4)):
        tnp = raw[raw >= 0]
        host = prepare_conformer_layout(
            pbt.rotamer_kinforest, pbt.max_n_atoms, nat_bt, tnp
        )
        out = br._prepare_conformer_layout_device(
            pbt, torch.as_tensor(tnp, dtype=_I64, device=torch_device)
        )
        na, offs, tot, kf, nd, sc, gn, idl = out
        assert tot == host.total and gn.device.type == "cpu" and gn.dtype == _I32
        for nm, act in zip(fields, (na, offs, kf, nd, sc, gn, idl)):
            assert_array_equal(act.cpu().numpy(), getattr(host, nm))


@pytest.mark.parametrize(
    ("rel_path", "load_kwargs"),
    [
        ("pdb/1bna.pdb", {}),
        (
            "covalent_fixtures/lys_biotin_1bdo.cif",
            {"prepare_ligands": True, "ligand_seed": 42},
        ),
    ],
)
def test_device_build_rotamers_matches_cpu(torch_device, rel_path, load_kwargs):
    if torch_device.type == "cpu":
        pytest.skip("Device vs CPU parity test requires a non-CPU device")
    dp = Path(tmol.__file__).resolve().parent / "tests" / "data" / rel_path

    def build_on(dev):
        pose, ctx = tmol.pose_stack_from_file(
            str(dp), device=dev, return_context=True, **load_kwargs
        )
        sf = tmol.beta2016_score_function(ctx.parameter_database, device=dev)
        task = PackerTask(pose, PackerPalette())
        default_relax_task_operation(pose, sf)(task)
        return build_rotamers(
            pose, SetPackerTask.from_packer_task(task), ctx.parameter_database.chemical
        )[1]

    rc, rd = build_on(torch.device("cpu")), build_on(torch_device)
    rfs = (
        "block_type_ind_for_rot coord_offset_for_rot n_rots_for_block rot_offset_for_block "
        "n_rots_for_pose rot_offset_for_pose pose_for_rot block_ind_for_rot"
    ).split()
    for f in rfs:
        assert_array_equal(getattr(rd, f).cpu().numpy(), getattr(rc, f).cpu().numpy())
    assert_close(rd.coords.cpu(), rc.coords.cpu(), rtol=1e-4, atol=1e-4)


def test_rotamer_device_caches_cuda_cross_stream_wait(
    default_database, ubq_pdb, monkeypatch
):
    dev = _cuda_or_skip("CUDA required for cross-stream readiness test")
    waits, orig_w = [], torch.cuda.Stream.wait_event

    def rec(stream, event):
        waits.append((stream, event))
        return orig_w(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", rec)
    prod_s, cons_s = (torch.cuda.Stream(device=dev) for _ in range(2))

    def chk(fetch, idx):
        waits.clear()
        with torch.cuda.stream(prod_s):
            pr = fetch()
        with torch.cuda.stream(cons_s):
            co = fetch()
            obs = co[idx].clone()
            done = torch.cuda.Event()
            done.record(cons_s)
        done.synchronize()
        ev = next(e for s, e in waits if s == prod_s)
        assert co is pr and (cons_s, ev) in waits and obs.shape == pr[idx].shape

    pbt = _fragment(ubq_pdb, dev, 8).packed_block_types
    _annotate(pbt, (FixedAAChiSampler(),), default_database.chemical, all_=True)
    chk(lambda: br._rotamer_kinforest_device_tables(pbt, dev), 0)
    gp, _ = group_pose("lys_biotin_1bdo", dev)
    key, rk = _first_group_kf(gp, ConjugatedChiSampler())
    chk(
        lambda: ConjugatedChiSampler._group_device_kinforest(
            gp.packed_block_types, key, rk, dev
        ),
        1,
    )

    pl = _fragment(ubq_pdb, dev, 12)
    pbtl = pl.packed_block_types
    _annotate(pbtl, (FixedAAChiSampler(),), default_database.chemical, all_=True)
    with torch.cuda.stream(prod_s):
        pt = br._rotamer_kinforest_device_tables(pbtl, dev)
        exp_f = pt[0].clone()
    with torch.cuda.stream(cons_s):
        ct = br._rotamer_kinforest_device_tables(pbtl, dev)
        torch.cuda._sleep(50_000_000)
        cop = ct[0].clone()
        dl = torch.cuda.Event()
        dl.record(cons_s)
    del pl, pbtl, pt, ct
    gc.collect()
    with torch.cuda.stream(prod_s):
        assert torch.full_like(exp_f, -123456).numel() == exp_f.numel()
    dl.synchronize()
    torch.cuda.synchronize()
    assert torch.equal(cop, exp_f)


def test_pbt_cpu_does_not_retain_cuda_rotamer_caches():
    dev = _cuda_or_skip("CUDA required for CUDA cache retention test")
    pc, ctx = group_pose("lys_biotin_1bdo", dev)
    pbt = pc.packed_block_types
    _annotate(pbt, (FixedAAChiSampler(),), ctx.parameter_database.chemical, all_=True)
    tabs = br._rotamer_kinforest_device_tables(pbt, dev)
    kf, id1 = _group_dev_kf(pc, ConjugatedChiSampler(), dev)
    refs = (weakref.ref(tabs[0]), weakref.ref(kf.id), weakref.ref(id1))
    pcpu = pbt.cpu()
    assert not hasattr(pcpu, "_rotamer_kinforest_device_tables")
    assert not hasattr(pcpu, "_conjugated_device_kinforest_cache")
    del pc, pbt, tabs, kf, id1, ctx
    gc.collect()
    assert all(r() is None for r in refs) and pcpu.device.type == "cpu"


def test_build_rotamers_inference_mode_then_grad_on_linked_pose(torch_device):
    pose, ctx = linked_pose("external", torch_device)
    chem = ctx.parameter_database.chemical
    task = _repack(pose, IncludeCurrentSampler(), to_set=False)
    smp = sm._add_conjugated_group_sampler(task, pose, sampler=ConjugatedChiSampler())
    st = SetPackerTask.from_packer_task(task)
    with torch.inference_mode():
        _, r_inf = build_rotamers(pose, st, chem)
    pbt = pose.packed_block_types
    assert all(
        not t.is_inference()
        for t in br._rotamer_kinforest_device_tables(pbt, torch_device)[:4]
    )
    kf, id1 = _group_dev_kf(pose, smp, torch_device)
    assert not kf.id.is_inference() and not id1.is_inference()
    _, r_g = build_rotamers(_grad_pose(pose), st, chem)
    assert torch.isfinite(r_g.coords).all()
    assert_close(r_g.coords.detach(), r_inf.coords, rtol=1e-5, atol=1e-5)


def test_empty_na_samples_cpu_pose_with_pbt_cpu_after_cuda_warmup(
    default_database, ubq_pdb
):
    cdev = _cuda_or_skip("CUDA required for CUDA-warmup to pbt.cpu() NA device test")
    cpu = torch.device("cpu")
    pc = _fragment(ubq_pdb, cdev, 6)
    pbtc = _fresh_pbt(pc.packed_block_types, cdev)
    nac = NaChiRotamerSampler.from_database(default_database, device=cdev)
    cc = nac.annotate_packed_block_types(pbtc)
    assert cc["chi_atom"].device.type == "cuda"
    pbtu = pbtc.cpu()
    assert pbtu.na_chi_sampler_cache["chi_atom"].device.type == "cuda"
    pu = attr.evolve(pc.to(cpu), packed_block_types=pbtu)
    nau = NaChiRotamerSampler.from_database(default_database, device=cpu)
    out = nau.sample_chi_for_poses(pu, _repack(pu, nau))
    assert len(out) == 4 and all(t.device.type == "cpu" for t in out)
    assert pbtu.na_chi_sampler_cache["chi_atom"].device.type == "cpu"
    be = backend_for_array(pu.coords)
    assert all(t.device.type == "cpu" for t in nau._empty_na_samples(be, cpu, cc, (3,)))


def test_conjugated_group_coords_returns_detached_dofs(torch_device):
    pose, _ = group_pose("lys_biotin_1bdo", torch_device)
    pose = _grad_pose(pose)
    smp = ConjugatedChiSampler()
    grp, cols, confs = smp.group_conformers(pose)[0]
    assert cols
    _, stk, _ = smp.group_coords(pose, grp, cols, confs)
    assert not stk.requires_grad and stk.grad_fn is None


def test_conjugated_sampler_subclass_group_coords_override_called(torch_device):
    calls = []

    class _Spy(ConjugatedChiSampler):
        def group_coords(self, pose_stack, group, columns, conformers):
            calls.append((group, len(columns), int(conformers.shape[0])))
            return super().group_coords(pose_stack, group, columns, conformers)

    pose, ctx = group_pose("lys_biotin_1bdo", torch_device)
    chem, db = ctx.parameter_database.chemical, ctx.parameter_database
    bt, bs = group_task(pose, db)
    _, rb = build_rotamers(pose, SetPackerTask.from_packer_task(bt), chem)
    st, _ = group_task(pose, db, sampler=_Spy(library_sampler=bs.library_sampler))
    _, rs = build_rotamers(pose, SetPackerTask.from_packer_task(st), chem)
    assert len(calls) > 0
    assert_close(rs.coords, rb.coords, rtol=1e-5, atol=1e-5)


def test_build_rotamers_differentiable_through_mainchain_and_chi_dofs(
    ubq_pdb, default_database, torch_device, dun_sampler
):
    """Differentiable current-only rotamers and _CopyMainchainDofs propagate gradients."""
    pose, chem = _fragment(ubq_pdb, torch_device, 5), default_database.chemical
    pg = _grad_pose(pose)
    coords = pg.coords
    _, rc = build_rotamers(pg, _repack(pg, FixedAAChiSampler()), chem)
    (g,) = torch.autograd.grad((rc.coords**2).sum(), coords)
    assert (
        g.shape == coords.shape
        and torch.isfinite(g).all()
        and float(g.abs().sum()) > 0.0
    )
    st = _repack(pg, dun_sampler)
    with pytest.raises(NotImplementedError, match="inverse-kinematics"):
        build_rotamers(pg, st, chem)
    pbt = pose.packed_block_types
    _annotate(pbt, (dun_sampler,), chem, all_=True)
    _, pose_dofs = br._measure_pose_dofs(pose)
    src = pose_dofs.detach().clone().requires_grad_(True)
    ci = torch.arange(int(st.cons_bt_pose.shape[0]), dtype=_I64, device=torch_device)
    bfr = st.cons_bt_block_type.to(_I64)
    offs = exclusive_cumsum(pbt.n_atoms[bfr].to(_I64))
    nr = int(offs[-1]) + int(pbt.n_atoms[bfr[-1]]) + 1
    dbase = torch.zeros(
        (nr, 9), dtype=src.dtype, device=torch_device, requires_grad=True
    )
    dmut = dbase.clone()
    meta, si = br.mainchain_copy_metadata(
        pose, st, dun_sampler.sampler_name(), ci, bfr, ci, offs
    )
    br.copy_mainchain_dofs(*meta, src, dmut, si)
    gs, gd = torch.autograd.grad((dmut * 2.0).sum(), (src, dbase))
    assert (
        torch.isfinite(gs).all()
        and torch.isfinite(gd).all()
        and float(gs.abs().sum()) > 0.0
    )


def test_rotamer_kinforest_device_cache_invalidates_on_frame_change(
    ubq_pdb, default_database, torch_device
):
    _assert_frame_mut(ubq_pdb, default_database, torch_device, inplace=False)


def test_rotamer_kinforest_cpu_observes_inplace_frame_mutation(
    ubq_pdb, default_database
):
    _assert_frame_mut(ubq_pdb, default_database, torch.device("cpu"), inplace=True)


def test_pack_import_does_not_require_native_extension():
    code = (
        "import importlib.abc, sys\n"
        "class _NoNative(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'tmol._C': raise ModuleNotFoundError(fullname, name=fullname)\n"
        "sys.meta_path.insert(0, _NoNative())\n"
        "import tmol.pack\n"
        "from tmol.pack import FixedAAChiSampler\n"
        "assert isinstance(FixedAAChiSampler(), FixedAAChiSampler)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_compact_conformer_forest_sync_free_and_zero_atom_safe(
    ubq_pdb, default_database, torch_device
):
    pose = _fragment(ubq_pdb, torch_device, 4)
    st = _repack(pose, _dunbrack(default_database, torch_device), default_pal=True)
    build_rotamers(pose, st, default_database.chemical)
    pbt, bt = pose.packed_block_types, pose.block_type_ind.flatten().long()
    na = pbt.n_atoms[bt].long()
    nz = na.clone()
    nz[1] = nz[-1] = 0
    tot, totz = int(na.sum()), int(nz.sum())

    def run(c, t):
        s = c.cumsum(0) - c
        return s, br._compact_conformer_forest_device(pbt, bt, c, s, s, t, torch_device)

    run(na, tot)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        s0, c0 = run(na, tot)
        sz, cz = run(nz, totz)
    finally:
        if torch_device.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")
    assert int(c0[2, 0]) == 0 and torch.all(c0[2, s0 + 1] == 0)
    assert all(int(cz[2, i]) == 0 for i in (0, int(sz[0]) + 1, int(sz[2]) + 1))


def test_dunbrack_subclass_none_annotation_hooks(
    ubq_pdb, default_database, torch_device
):
    pose = _fragment(ubq_pdb, torch_device, 4)
    base, pbt = _dunbrack(default_database, torch_device), _fresh_pbt(
        pose.packed_block_types, torch_device
    )
    seen_rt, seen_pbt = [], []

    class _Obs(DunbrackChiSampler):
        def annotate_residue_type(self, restype):
            seen_rt.append(restype.name)
            super().annotate_residue_type(restype)

        def annotate_packed_block_types(self, packed_block_types):
            seen_pbt.append(packed_block_types)
            super().annotate_packed_block_types(packed_block_types)

    obs = _Obs(base.dun_param_resolver)
    obs.annotate_packed_block_types(pbt)
    bi = pose.block_type_ind.flatten().long()
    defined = obs.defines_rotamers_for_block_types(pbt, bi)
    assert len(seen_rt) == len(pbt.active_block_types)
    assert len(seen_pbt) >= 2 and defined.shape == bi.shape
