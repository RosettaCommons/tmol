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
from tmol.pack.rotamer import _build_rotamers as br
from tmol.pack.rotamer import _samplers as sm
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
_dof_copy = sm._create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler


def _frag(ubq_pdb, device, n):
    return pdb_fragment(tmol, ubq_pdb, device, n)


def _dun(db, device):
    return create_dunbrack_sampler_from_database(db, device=device)


def _i32(arr, device):
    return torch.tensor(arr, dtype=torch.int32, device=device)


def _repack_task(poses, *samplers, to_set_task=True, default_palette=False):
    task = PackerTask(poses) if default_palette else PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    for sampler in samplers:
        task.add_conformer_sampler(sampler)
    return SetPackerTask.from_packer_task(task) if to_set_task else task


def _annotate_pbt(pbt, samplers, chem_db, restypes=None):
    for rt in pbt.active_block_types if restypes is None else restypes:
        br._annotate_restype(rt, samplers, chem_db)
    br._annotate_packed_block_types(pbt)


def _annotate_all(chem_db, samplers, pbt):
    br._annotate_everything(chem_db, samplers, pbt)


def _fresh_pbt(src_pbt, device):
    return PackedBlockTypes.from_restype_list(
        src_pbt.chem_db, src_pbt.restype_set, src_pbt.active_block_types, device=device
    )


def _with_grad_coords(pose):
    return attr.evolve(pose, coords=pose.coords.detach().clone().requires_grad_(True))


def _cuda_device_or_skip(reason):
    if not torch.cuda.is_available():
        pytest.skip(reason)
    return torch.device("cuda", torch.cuda.current_device())


def _first_group_kinforest(pose, sampler):
    group, _, _ = sampler.group_conformers(pose)[0]
    bt_tuple = tuple(pose.block_type_ind[group.pose, list(group.blocks)].tolist())
    rot_kf, _ = sampler._group_kinforest(pose, group, block_type_tuple=bt_tuple)
    return (bt_tuple, group.links), rot_kf


def _group_device_kf(pose, sampler, device):
    key, rot_kf = _first_group_kinforest(pose, sampler)
    return ConjugatedChiSampler._group_device_kinforest(
        pose.packed_block_types, key, rot_kf, device
    )


def _assert_frame_mutation_invalidates(ubq_pdb, default_database, device, *, inplace):
    pose = _frag(ubq_pdb, device, 4)
    set_task = _repack_task(pose, _dun(default_database, device), default_palette=True)
    pbt, chem = pose.packed_block_types, default_database.chemical

    orig = build_rotamers(pose, set_task, chem)[1].coords.clone()
    rk, bid = pbt.rotamer_kinforest, int(pose.block_type_ind[0, 0])
    if inplace:
        rk.frame_x[bid, 0], rk.frame_z[bid, 0] = rk.frame_z[bid, 0], rk.frame_x[bid, 0]
        changed = rk
    else:
        fx, fz = rk.frame_x.copy(), rk.frame_z.copy()
        fx[bid, 0], fz[bid, 0] = fz[bid, 0], fx[bid, 0]
        changed = pbt.rotamer_kinforest = attr.evolve(rk, frame_x=fx, frame_z=fz)

    warm = build_rotamers(pose, set_task, chem)[1].coords.clone()
    pbt.rotamer_kinforest = attr.evolve(changed, id=changed.id.copy())
    cold = build_rotamers(pose, set_task, chem)[1].coords.clone()
    assert float((orig - warm).abs().max()) > 1.0 and torch.equal(warm, cold)


def test_measure_pose_dofs(default_database, ubq_pdb, torch_device, dun_sampler):
    """Create single residue kinforests for the original pose and refold."""
    poses = _frag(ubq_pdb, torch_device, 76)
    pbt = poses.packed_block_types
    _annotate_pbt(pbt, (dun_sampler, FixedAAChiSampler()), default_database.chemical)
    orig_kf, orig_dofs = br._measure_pose_dofs(poses)
    scans = br._construct_scans_for_conformers(
        pbt,
        poses.block_type_ind.view(-1).cpu().numpy(),
        pbt.n_atoms[poses.block_type_ind64.view(-1)].to(torch.int32),
        poses.block_coord_offset64.view(-1).cpu().numpy(),
    )
    rot_coords = br._calculate_rotamer_coords(
        pbt, poses.max_n_pose_atoms, orig_kf, *scans, orig_dofs
    )
    assert_close(rot_coords, poses.coords.view(-1, 3))


def test_inv_kin_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    chem_db, p = default_database.chemical, _frag(ubq_pdb, torch_device, 4)
    rs = p.packed_block_types.restype_set
    leu_rt, met_rt = rs.restype_map["LEU"][0], rs.restype_map["MET"][0]
    pbt = PackedBlockTypes.from_restype_list(
        chem_db, rs, [leu_rt, met_rt], device=torch_device
    )
    _annotate_pbt(pbt, (dun_sampler, FixedAAChiSampler()), chem_db, (leu_rt, met_rt))

    def kf_cols(rk):
        cols = (
            (-1, rk.id),
            (0, rk.doftype),
            *((0, getattr(rk, f) + 1) for f in _FOREST_FIELDS[2:]),
        )
        return tuple(_i32(numpy.concatenate(([v], a)), torch_device) for v, a in cols)

    met_id, met_dt, met_par, met_fx, met_fy, met_fz = kf_cols(met_rt.rotamer_kinforest)

    def z(shape):
        return torch.zeros(shape, dtype=torch.float32, device=torch_device)

    coords = torch.cat((z((1, 3)), p.coords[0, met_id[1:].to(torch.int64)]))
    dofs_orig = _inverse_kin(coords, met_par, met_fx, met_fy, met_fz, met_dt)
    leu_rk = leu_rt.rotamer_kinforest
    dofs_new = torch.cat(
        (
            z((1, 9)),
            torch.tensor(leu_rk.dofs_ideal, dtype=torch.float32, device=torch_device),
        )
    )

    fp = pbt.mc_fingerprints
    dun_ind, met_fp = (
        fp.sampler_mapping[dun_sampler.sampler_name()],
        fp.source_fingerprint[1],
    )
    for i in range(fp.atom_mapping.shape[3]):
        leu_at, met_at = (
            fp.atom_mapping[dun_ind, met_fp, 0, i],
            fp.source_atom_mapping[1, i],
        )
        if leu_at >= 0 and met_at >= 0:
            dofs_new[leu_rk.kinforest_idx[leu_at] + 1] = dofs_orig[
                met_rt.rotamer_kinforest.kinforest_idx[met_at] + 1
            ]
    for atom_name, deg in (("CB", 180), ("CG", -60)):
        dofs_new[leu_rk.kinforest_idx[leu_rt.atom_to_idx[atom_name]] + 1, 3] = (
            numpy.radians(deg)
        )

    def _p(arr, dev=torch_device):
        t = arr if torch.is_tensor(arr) else _i32(arr, dev)
        return torch.nn.Parameter(t, requires_grad=False)

    new_coords = _forward_with_ht_op(
        dofs_new,
        _p(leu_rk.nodes),
        _p(leu_rk.scans),
        _p(leu_rk.gens, None),
        _p(torch.stack(kf_cols(leu_rk), dim=1)),
    )[0]
    assert new_coords.shape == (leu_rt.n_atoms + 1, 3)

    reordered = z((leu_rt.n_atoms, 3))
    reordered[leu_rk.id] = new_coords[1:]
    for at in _BB_ATOMS:
        assert (
            torch.norm(
                p.coords[0, met_rt.atom_to_idx[at]] - reordered[leu_rt.atom_to_idx[at]]
            )
            < 1e-5
        )


@pytest.mark.parametrize("lengths", [(25,), (11, 76)], ids=["single", "padded"])
def test_measure_original_dofs(
    lengths, default_database, ubq_pdb, torch_device, dun_sampler
):
    """Refold every real atom with the original pose offsets and compact scan offsets."""
    frags = [_frag(ubq_pdb, torch_device, n) for n in lengths]
    poses = (
        frags[0]
        if len(frags) == 1
        else PoseStackBuilder.from_poses(frags, device=torch_device)
    )
    task = _repack_task(
        poses, dun_sampler, FixedAAChiSampler(), to_set_task=len(frags) > 1
    )
    pbt = poses.packed_block_types
    _annotate_pbt(pbt, tuple(task.conformer_samplers), default_database.chemical)

    real = poses.block_type_ind != -1
    types = poses.block_type_ind[real]
    n_atoms, types_np = pbt.n_atoms[types.long()], types.cpu().numpy()
    starts = (
        torch.arange(poses.n_poses, device=poses.device)[:, None]
        * poses.max_n_pose_atoms
    )
    offsets = (poses.block_coord_offset64 + starts)[real]
    forest = br._construct_kinforest_for_conformers(
        pbt,
        types_np,
        n_atoms.sum().item(),
        n_atoms,
        offsets.cpu().numpy(),
        torch_device,
    )
    coords = poses.coords.view(-1, 3)
    dofs = br._measure_dofs_from_orig_coords(
        coords if len(frags) == 1 else coords.flatten(), forest
    )
    nodes, scans, gens = br._construct_scans_for_conformers(
        pbt, types_np, n_atoms, exclusive_cumsum(n_atoms).long().cpu().numpy()
    )
    stacked = torch.stack(tuple(getattr(forest, f) for f in _FOREST_FIELDS), dim=1)
    refolded = _forward_with_ht_op(
        dofs,
        _i32(nodes, torch_device),
        _i32(scans, torch_device),
        _i32(gens, "cpu"),
        stacked,
    )[0]
    ids = forest.id[1:].long()
    expected = torch.repeat_interleave(
        offsets - exclusive_cumsum(n_atoms), n_atoms.long()
    )
    assert_close(
        ids.sort().values, expected + torch.arange(len(ids), device=poses.device)
    )
    assert_almost_equal(
        coords[ids].cpu().numpy(), refolded[1:].cpu().numpy(), decimal=5
    )


@pytest.fixture
def backbone_copy_plan(default_database, ubq_pdb, torch_device, dun_sampler):
    """Two LEU conformers per residue in a jagged batch of nonterminal residues."""
    poses = PoseStackBuilder.from_poses(
        [
            no_termini_pose_stack_from_pdb(
                ubq_pdb, torch_device, residue_start=1, residue_end=end
            )
            for end in (3, 4)
        ],
        device=torch_device,
    )
    task = PackerTask(poses, PackerPalette())
    task.restrict_absent_name3s({"LEU"})
    for s in (dun_sampler, FixedAAChiSampler()):
        task.add_conformer_sampler(s)
    task = SetPackerTask.from_packer_task(task)

    pbt = poses.packed_block_types
    names = [bt.name for bt in pbt.active_block_types]
    assert "LEU" in names
    leu_ind = names.index("LEU")
    _annotate_all(default_database.chemical, tuple(task.conformer_samplers), pbt)

    leu_gbts = torch.nonzero(
        (task.cons_bt_block_type == leu_ind) & task.is_cons_bt_allowed, as_tuple=True
    )[0]
    assert leu_gbts.numel() == 5
    gbt_for_rot = leu_gbts.repeat_interleave(2)
    indices = torch.arange(10, dtype=torch.int64, device=torch_device)
    counts = torch.zeros_like(task.cons_bt_block_type, dtype=torch.int32)
    counts[leu_gbts] = 2
    args = dict(
        poses=poses,
        task=task,
        sampler_name=dun_sampler.sampler_name(),
        gbt_for_rot=gbt_for_rot,
        block_type_ind_for_rot=torch.full_like(indices, leu_ind),
        conf_inds_for_sampler=indices,
        sampler_n_rots_for_gbt=counts,
        sampler_gbt_for_rotamer=gbt_for_rot.int(),
        n_dof_atoms_offset_for_rot=indices * 19,
    )

    def backbone(bt):
        return [
            bt.rotamer_kinforest.kinforest_idx[bt.atom_to_idx[n]] for n in _BB_ATOMS
        ]

    dst = numpy.array(backbone(pbt.active_block_types[leu_ind]), dtype=numpy.int64)
    dst_gold = dst + numpy.arange(10)[:, None] * 19 + 1
    sources = [
        poses.block_type(i, j) for i, size in enumerate((2, 3)) for j in range(size)
    ]
    offsets = numpy.cumsum([0] + [bt.n_atoms for bt in sources[:-1]])
    src = numpy.array([backbone(bt) for bt in sources], dtype=numpy.int64)
    src_gold = numpy.repeat(src + offsets[:, None] + 1, 2, axis=0)
    return args, dst_gold, src_gold


def check_backbone_copy_plan(plan):
    args, dst_gold, src_gold = plan
    dst, src = _dof_copy(**args)
    assert_equal(dst_gold.ravel(), dst.cpu().numpy())
    assert_equal(src_gold.ravel(), src.cpu().numpy())
    return dst, src


def test_create_dof_inds_to_copy_from_orig_to_rotamers(backbone_copy_plan):
    check_backbone_copy_plan(backbone_copy_plan)


@pytest.mark.parametrize("selected", [[9, 0, 5, 2, 7], list(range(9, -1, -1))])
def test_selected_order_matches_named_backbone_atom_oracle(
    selected, backbone_copy_plan, torch_device, monkeypatch
):
    full = check_backbone_copy_plan(backbone_copy_plan)
    args, _, _ = backbone_copy_plan
    selection = torch.tensor(selected, dtype=torch.int64, device=torch_device)
    rows = args["gbt_for_rot"][selection]
    args.update(
        conf_inds_for_sampler=selection,
        sampler_gbt_for_rotamer=rows.int(),
        sampler_n_rots_for_gbt=torch.bincount(
            rows, minlength=len(args["sampler_n_rots_for_gbt"])
        ).int(),
    )

    def host_copy(*_args, **_kwargs):
        raise AssertionError("DOF-copy indexing must stay on the tensor device")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", host_copy)
        result = _dof_copy(**args)
    for actual, all_rows in zip(result, full, strict=True):
        assert_close(
            actual, all_rows.reshape(10, 6)[selection].reshape(-1), rtol=0, atol=0
        )
    pbt = args["poses"].packed_block_types
    _, kfo = br._chi4_and_kfo_device_tables(pbt, torch_device)
    assert kfo is br._kinforest_device_indices(pbt, torch_device)


def test_empty_selection_needs_no_pose_annotations(torch_device):
    empty = torch.empty(0, dtype=torch.int64, device=torch_device)
    dst, src = _dof_copy(
        None, None, "unused", empty, empty, empty, empty.int(), empty.int(), empty
    )
    assert dst is empty and src is empty


def test_no_retained_regions_produce_an_empty_plan(torch_device):
    pose = SimpleNamespace(
        packed_block_types=SimpleNamespace(
            mc_fingerprints=SimpleNamespace(atom_mapping=torch.empty(0, 0, 1, 0))
        )
    )
    row = torch.zeros(1, dtype=torch.int64, device=torch_device)
    dst, src = _dof_copy(pose, None, "unused", row, row, row, row.int(), row.int(), row)
    assert dst.numel() == src.numel() == 0 and dst.device == src.device == torch_device


def test_create_dof_inds_to_copy_from_orig_to_rotamers2(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    poses = PoseStackBuilder.from_poses(
        [_frag(ubq_pdb, torch_device, 6)] * 3, device=torch_device
    )
    task = _repack_task(poses, dun_sampler, FixedAAChiSampler())
    pbt = poses.packed_block_types
    _annotate_all(default_database.chemical, tuple(task.conformer_samplers), pbt)

    gbt_for_rot = task.allowed_cons_bt.repeat_interleave(2)
    bt_for_rot = task.cons_bt_block_type[gbt_for_rot]
    assert gbt_for_rot.numel() == 36
    n_rots = torch.zeros_like(task.cons_bt_block_type, dtype=torch.int32)
    n_rots[task.allowed_cons_bt] = 2

    dst, src = _dof_copy(
        poses,
        task,
        dun_sampler.sampler_name(),
        gbt_for_rot,
        bt_for_rot,
        torch.arange(36, dtype=torch.int64, device=torch_device),
        n_rots,
        gbt_for_rot.to(torch.int32),
        exclusive_cumsum(pbt.n_atoms[bt_for_rot]),
    )
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    assert src_np.shape[0] == dst_np.shape[0] and src_np.shape[0] % 3 == 0

    n_ats = torch.sum(pbt.n_atoms[poses.block_type_ind[0].to(torch.int64)]).item()
    n_rot_ats = torch.sum(pbt.n_atoms[bt_for_rot[:12]]).item()
    src_chunks, dst_chunks = numpy.split(src_np, 3), numpy.split(dst_np, 3)
    for k in (1, 2):
        assert_equal(src_chunks[0] - 1, src_chunks[k] - 1 - k * n_ats)
        assert_equal(dst_chunks[0] - 1, dst_chunks[k] - 1 - k * n_rot_ats)


@pytest.fixture
def repeated_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    """Assemble the six identical forests independently of build_rotamers."""
    poses = PoseStackBuilder.from_poses(
        [_frag(ubq_pdb, torch_device, 76)] * 6, device=torch_device
    )
    task = _repack_task(poses, dun_sampler, FixedAAChiSampler())
    samplers = tuple(task.conformer_samplers)
    pbt = poses.packed_block_types
    _annotate_all(default_database.chemical, samplers, pbt)

    samples = [s.create_samples_for_poses(poses, task) for s in samplers]
    _, _, owners, built, indices = br._merge_conformer_samples(samples)
    owners = owners.long()
    types = task.cons_bt_block_type[owners].long()
    counts = pbt.n_atoms[types]
    starts, total = exclusive_cumsum(counts.long(), return_totals=True)
    total = total.item()
    offsets, host_types = starts.cpu().numpy(), types.int().cpu().numpy()
    forest = br._construct_kinforest_for_conformers(
        pbt, host_types, total, counts.int(), offsets, pbt.device
    )
    assert forest is not None
    scans = br._construct_scans_for_conformers(pbt, host_types, counts, offsets)
    orig_forest, orig_dofs = br._measure_pose_dofs(poses)
    dofs = torch.zeros((total + 1, 9), dtype=torch.float32, device=pbt.device)
    dofs[1:] = pbt.rotamer_kinforest.dofs_ideal[types][pbt.atom_is_real[types] != 0]
    prefix = (poses, task, orig_forest, orig_dofs, owners, types, starts)
    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(*prefix, built[i], indices[i], *samples[i], dofs)
    return SimpleNamespace(
        poses=poses, task=task, owners=owners, forest=forest, scans=scans, dofs=dofs
    )


def test_create_dofs_for_many_rotamers(repeated_rotamers):
    dofs = repeated_rotamers.dofs[1:].cpu().numpy()
    assert len(dofs) % repeated_rotamers.poses.n_poses == 0
    first, *copies = numpy.split(dofs, repeated_rotamers.poses.n_poses)
    for copy in copies:
        assert_almost_equal(first, copy, decimal=5)


def test_rotamer_coordinates_and_origins(repeated_rotamers):
    batch = repeated_rotamers
    total = len(batch.dofs) - 1
    coords = br._calculate_rotamer_coords(
        batch.poses.packed_block_types, total, batch.forest, *batch.scans, batch.dofs
    )
    counts, starts, per_block, offsets, poses, blocks = br._get_rotamer_origin_data(
        batch.task, batch.owners
    )
    assert (
        coords is not None
        and coords.shape == (total, 3)
        and torch.isfinite(coords).all()
    )
    assert_close(poses.long(), batch.task.cons_bt_pose[batch.owners].long())
    assert_close(blocks.long(), batch.task.cons_bt_block[batch.owners].long())
    assert_close(counts, per_block.sum(1).to(counts.dtype))
    assert_close(starts, exclusive_cumsum(counts))
    assert_close(offsets.flatten(), exclusive_cumsum(per_block.flatten()))


def test_conjugated_sampler_fingerprint_cache_reuse(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    chem_db = default_database.chemical
    pbt = _frag(ubq_pdb, torch_device, 12).packed_block_types
    samplers = (dun_sampler, ConjugatedChiSampler(library_sampler=dun_sampler))
    _annotate_all(chem_db, samplers, pbt)
    first_fp = pbt.mc_fingerprints
    assert (
        fp_mod._packing_annotation_key(
            chem_db, samplers, (type(dun_sampler), ConjugatedChiSampler)
        )
        is not None
    )
    _annotate_all(chem_db, samplers, pbt)
    assert pbt.mc_fingerprints is first_fp


def test_device_conformer_layout_matches_host(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    poses = _frag(ubq_pdb, torch_device, 20)
    pbt = poses.packed_block_types
    _annotate_all(default_database.chemical, (dun_sampler,), pbt)
    n_atoms_by_type = numpy.asarray(
        [rt.n_atoms for rt in pbt.active_block_types], dtype=numpy.int32
    )
    base_types = poses.block_type_ind.reshape(-1).cpu().numpy().astype(numpy.int64)
    fields = ("n_atoms", "offsets", "forest", "nodes", "scans", "gens", "ideal_indices")

    for raw in (
        numpy.empty((0,), dtype=numpy.int64),
        base_types,
        numpy.tile(base_types, 4),
    ):
        types_np = raw[raw >= 0]
        host = prepare_conformer_layout(
            pbt.rotamer_kinforest, pbt.max_n_atoms, n_atoms_by_type, types_np
        )
        n_at, offs, total, forest, nodes, scans, gens, ideal = (
            br._prepare_conformer_layout_device(
                pbt, torch.as_tensor(types_np, dtype=torch.int64, device=torch_device)
            )
        )
        assert (
            total == host.total
            and gens.device.type == "cpu"
            and gens.dtype == torch.int32
        )
        for name, actual in zip(
            fields, (n_at, offs, forest, nodes, scans, gens, ideal)
        ):
            assert_array_equal(actual.cpu().numpy(), getattr(host, name))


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
    data_path = Path(tmol.__file__).resolve().parent / "tests" / "data" / rel_path

    def build_on(dev):
        pose, ctx = tmol.pose_stack_from_file(
            str(data_path), device=dev, return_context=True, **load_kwargs
        )
        sfxn = tmol.beta2016_score_function(ctx.parameter_database, device=dev)
        task = PackerTask(pose, PackerPalette())
        default_relax_task_operation(pose, sfxn)(task)
        return build_rotamers(
            pose, SetPackerTask.from_packer_task(task), ctx.parameter_database.chemical
        )[1]

    rot_cpu, rot_dev = build_on(torch.device("cpu")), build_on(torch_device)
    rot_fields = (
        "block_type_ind_for_rot coord_offset_for_rot n_rots_for_block "
        "rot_offset_for_block n_rots_for_pose rot_offset_for_pose "
        "pose_for_rot block_ind_for_rot"
    ).split()
    for field in rot_fields:
        assert_array_equal(
            getattr(rot_dev, field).cpu().numpy(), getattr(rot_cpu, field).cpu().numpy()
        )
    assert_close(rot_dev.coords.cpu(), rot_cpu.coords.cpu(), rtol=1e-4, atol=1e-4)


def test_rotamer_device_caches_cuda_cross_stream_wait(
    default_database, ubq_pdb, monkeypatch
):
    cuda_dev = _cuda_device_or_skip("CUDA required for cross-stream readiness test")
    waits, orig_wait = [], torch.cuda.Stream.wait_event

    def record_wait(stream, event):
        waits.append((stream, event))
        return orig_wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record_wait)
    producer, consumer = (torch.cuda.Stream(device=cuda_dev) for _ in range(2))

    def check_wait(fetch, idx):
        waits.clear()
        with torch.cuda.stream(producer):
            prod = fetch()
        with torch.cuda.stream(consumer):
            cons = fetch()
            observed = cons[idx].clone()
            done = torch.cuda.Event()
            done.record(consumer)
        done.synchronize()
        readiness = next(event for stream, event in waits if stream == producer)
        assert (
            cons is prod
            and (consumer, readiness) in waits
            and observed.shape == prod[idx].shape
        )

    pbt = _frag(ubq_pdb, cuda_dev, 8).packed_block_types
    _annotate_all(default_database.chemical, (FixedAAChiSampler(),), pbt)
    check_wait(lambda: br._rotamer_kinforest_device_tables(pbt, cuda_dev), 0)

    g_pose, _ = group_pose("lys_biotin_1bdo", cuda_dev)
    key, rot_kf = _first_group_kinforest(g_pose, ConjugatedChiSampler())
    check_wait(
        lambda: ConjugatedChiSampler._group_device_kinforest(
            g_pose.packed_block_types, key, rot_kf, cuda_dev
        ),
        1,
    )

    # Verify consumer stream lifetime protection (record_stream) when owner is dropped.
    p_life = _frag(ubq_pdb, cuda_dev, 12)
    pbt_life = p_life.packed_block_types
    _annotate_all(default_database.chemical, (FixedAAChiSampler(),), pbt_life)
    with torch.cuda.stream(producer):
        prod_t = br._rotamer_kinforest_device_tables(pbt_life, cuda_dev)
        expected_fields = prod_t[0].clone()
    with torch.cuda.stream(consumer):
        cons_t = br._rotamer_kinforest_device_tables(pbt_life, cuda_dev)
        torch.cuda._sleep(50_000_000)
        copied_fields = cons_t[0].clone()
        done_life = torch.cuda.Event()
        done_life.record(consumer)
    del p_life, pbt_life, prod_t, cons_t
    gc.collect()
    with torch.cuda.stream(producer):
        assert (
            torch.full_like(expected_fields, -123456).numel() == expected_fields.numel()
        )
    done_life.synchronize()
    torch.cuda.synchronize()
    assert torch.equal(copied_fields, expected_fields)


def test_pbt_cpu_does_not_retain_cuda_rotamer_caches():
    cuda_dev = _cuda_device_or_skip("CUDA required for CUDA cache retention test")
    pose_cuda, ctx = group_pose("lys_biotin_1bdo", cuda_dev)
    pbt_cuda = pose_cuda.packed_block_types
    _annotate_all(ctx.parameter_database.chemical, (FixedAAChiSampler(),), pbt_cuda)
    tables = br._rotamer_kinforest_device_tables(pbt_cuda, cuda_dev)
    kf, id_plus1 = _group_device_kf(pose_cuda, ConjugatedChiSampler(), cuda_dev)
    refs = (weakref.ref(tables[0]), weakref.ref(kf.id), weakref.ref(id_plus1))

    pbt_cpu = pbt_cuda.cpu()
    assert not hasattr(pbt_cpu, "_rotamer_kinforest_device_tables")
    assert not hasattr(pbt_cpu, "_conjugated_device_kinforest_cache")

    del pose_cuda, pbt_cuda, tables, kf, id_plus1, ctx
    gc.collect()
    assert all(r() is None for r in refs) and pbt_cpu.device.type == "cpu"


def test_build_rotamers_inference_mode_then_grad_on_linked_pose(torch_device):
    pose, ctx = linked_pose("external", torch_device)
    chem_db = ctx.parameter_database.chemical
    task = _repack_task(pose, IncludeCurrentSampler(), to_set_task=False)
    sampler = sm._add_conjugated_group_sampler(
        task, pose, sampler=ConjugatedChiSampler()
    )
    set_task = SetPackerTask.from_packer_task(task)

    with torch.inference_mode():
        _, rot_inf = build_rotamers(pose, set_task, chem_db)

    pbt = pose.packed_block_types
    assert all(
        not t.is_inference()
        for t in br._rotamer_kinforest_device_tables(pbt, torch_device)[:4]
    )
    kf, id_plus1 = _group_device_kf(pose, sampler, torch_device)
    assert not kf.id.is_inference() and not id_plus1.is_inference()

    _, rot_grad = build_rotamers(_with_grad_coords(pose), set_task, chem_db)
    assert torch.isfinite(rot_grad.coords).all()
    assert_close(rot_grad.coords.detach(), rot_inf.coords, rtol=1e-5, atol=1e-5)


def test_empty_na_samples_cpu_pose_with_pbt_cpu_after_cuda_warmup(
    default_database, ubq_pdb
):
    cuda_dev = _cuda_device_or_skip(
        "CUDA required for CUDA-warmup to pbt.cpu() NA device test"
    )
    cpu_dev = torch.device("cpu")
    pose_cuda = _frag(ubq_pdb, cuda_dev, 6)
    pbt_cuda = _fresh_pbt(pose_cuda.packed_block_types, cuda_dev)
    na_cuda = NaChiRotamerSampler.from_database(default_database, device=cuda_dev)
    cuda_cache = na_cuda.annotate_packed_block_types(pbt_cuda)
    assert cuda_cache["chi_atom"].device.type == "cuda"

    pbt_cpu = pbt_cuda.cpu()
    assert pbt_cpu.na_chi_sampler_cache["chi_atom"].device.type == "cuda"
    pose_cpu = attr.evolve(pose_cuda.to(cpu_dev), packed_block_types=pbt_cpu)
    na_cpu = NaChiRotamerSampler.from_database(default_database, device=cpu_dev)
    outputs = na_cpu.sample_chi_for_poses(pose_cpu, _repack_task(pose_cpu, na_cpu))
    assert len(outputs) == 4 and all(t.device.type == "cpu" for t in outputs)
    assert pbt_cpu.na_chi_sampler_cache["chi_atom"].device.type == "cpu"
    be = backend_for_array(pose_cpu.coords)
    assert all(
        t.device.type == "cpu"
        for t in na_cpu._empty_na_samples(be, cpu_dev, cuda_cache, (3,))
    )


def test_conjugated_group_coords_returns_detached_dofs(torch_device):
    pose, _ = group_pose("lys_biotin_1bdo", torch_device)
    pose_grad = _with_grad_coords(pose)
    sampler = ConjugatedChiSampler()
    group, columns, conformers = sampler.group_conformers(pose_grad)[0]
    assert columns
    _, stacked, _ = sampler.group_coords(pose_grad, group, columns, conformers)
    assert not stacked.requires_grad and stacked.grad_fn is None


def test_conjugated_sampler_subclass_group_coords_override_called(torch_device):
    calls = []

    class _SpyConjugatedChiSampler(ConjugatedChiSampler):
        def group_coords(self, pose_stack, group, columns, conformers):
            calls.append((group, len(columns), int(conformers.shape[0])))
            return super().group_coords(pose_stack, group, columns, conformers)

    pose, ctx = group_pose("lys_biotin_1bdo", torch_device)
    chem_db = ctx.parameter_database.chemical
    base_task, base_sampler = group_task(pose, ctx.parameter_database)
    _, rot_base = build_rotamers(
        pose, SetPackerTask.from_packer_task(base_task), chem_db
    )
    spy = _SpyConjugatedChiSampler(library_sampler=base_sampler.library_sampler)
    spy_task, _ = group_task(pose, ctx.parameter_database, sampler=spy)
    _, rot_spy = build_rotamers(pose, SetPackerTask.from_packer_task(spy_task), chem_db)
    assert len(calls) > 0
    assert_close(rot_spy.coords, rot_base.coords, rtol=1e-5, atol=1e-5)


def test_build_rotamers_differentiable_through_mainchain_and_chi_dofs(
    ubq_pdb, default_database, torch_device, dun_sampler
):
    """Differentiable current-only rotamers and _CopyMainchainDofs propagate gradients."""
    pose, chem = _frag(ubq_pdb, torch_device, 5), default_database.chemical
    pose_grad = _with_grad_coords(pose)
    coords = pose_grad.coords

    _, rot_cur = build_rotamers(
        pose_grad, _repack_task(pose_grad, FixedAAChiSampler()), chem
    )
    (grad,) = torch.autograd.grad((rot_cur.coords**2).sum(), coords)
    assert (
        grad.shape == coords.shape
        and torch.isfinite(grad).all()
        and float(grad.abs().sum()) > 0.0
    )

    set_task_chi = _repack_task(pose_grad, dun_sampler)
    with pytest.raises(NotImplementedError, match="inverse-kinematics"):
        build_rotamers(pose_grad, set_task_chi, chem)

    pbt = pose.packed_block_types
    _annotate_all(chem, (dun_sampler,), pbt)
    _, pose_dofs = br._measure_pose_dofs(pose)
    src = pose_dofs.detach().clone().requires_grad_(True)
    conf_inds = torch.arange(
        int(set_task_chi.cons_bt_pose.shape[0]), dtype=torch.int64, device=torch_device
    )
    bt_for_rot = set_task_chi.cons_bt_block_type.to(torch.int64)
    offsets = exclusive_cumsum(pbt.n_atoms[bt_for_rot].to(torch.int64))
    n_rows = int(offsets[-1]) + int(pbt.n_atoms[bt_for_rot[-1]]) + 1
    dst_base = torch.zeros(
        (n_rows, 9), dtype=src.dtype, device=torch_device, requires_grad=True
    )
    dst_mut = dst_base.clone()
    metadata, sampler_idx = br.mainchain_copy_metadata(
        pose,
        set_task_chi,
        dun_sampler.sampler_name(),
        conf_inds,
        bt_for_rot,
        conf_inds,
        offsets,
    )
    br.copy_mainchain_dofs(*metadata, src, dst_mut, sampler_idx)
    g_src, g_dst = torch.autograd.grad((dst_mut * 2.0).sum(), (src, dst_base))
    assert (
        torch.isfinite(g_src).all()
        and torch.isfinite(g_dst).all()
        and float(g_src.abs().sum()) > 0.0
    )


def test_rotamer_kinforest_device_cache_invalidates_on_frame_change(
    ubq_pdb, default_database, torch_device
):
    _assert_frame_mutation_invalidates(
        ubq_pdb, default_database, torch_device, inplace=False
    )


def test_rotamer_kinforest_cpu_observes_inplace_frame_mutation(
    ubq_pdb, default_database
):
    _assert_frame_mutation_invalidates(
        ubq_pdb, default_database, torch.device("cpu"), inplace=True
    )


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
    pose = _frag(ubq_pdb, torch_device, 4)
    build_rotamers(
        pose,
        _repack_task(pose, _dun(default_database, torch_device), default_palette=True),
        default_database.chemical,
    )

    pbt, bt = pose.packed_block_types, pose.block_type_ind.flatten().long()
    n_atoms = pbt.n_atoms[bt].long()
    n_zero = n_atoms.clone()
    n_zero[1] = n_zero[-1] = 0

    total, total_zero = int(n_atoms.sum()), int(n_zero.sum())

    def _run(counts, tot):
        starts = counts.cumsum(0) - counts
        return starts, br._compact_conformer_forest_device(
            pbt, bt, counts, starts, starts, tot, torch_device
        )

    _run(n_atoms, total)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        starts, compact = _run(n_atoms, total)
        starts_zero, compact_zero = _run(n_zero, total_zero)
    finally:
        if torch_device.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")

    assert int(compact[2, 0]) == 0 and torch.all(compact[2, starts + 1] == 0)
    assert all(
        int(compact_zero[2, idx]) == 0
        for idx in (0, int(starts_zero[0]) + 1, int(starts_zero[2]) + 1)
    )


def test_dunbrack_subclass_none_annotation_hooks(
    ubq_pdb, default_database, torch_device
):
    pose = _frag(ubq_pdb, torch_device, 4)
    base = _dun(default_database, torch_device)
    pbt = _fresh_pbt(pose.packed_block_types, torch_device)
    seen_rt, seen_pbt = [], []

    class _ObserverSampler(DunbrackChiSampler):
        def annotate_residue_type(self, restype):
            seen_rt.append(restype.name)
            super().annotate_residue_type(restype)

        def annotate_packed_block_types(self, packed_block_types):
            seen_pbt.append(packed_block_types)
            super().annotate_packed_block_types(packed_block_types)

    obs = _ObserverSampler(base.dun_param_resolver)
    obs.annotate_packed_block_types(pbt)
    bt_inds = pose.block_type_ind.flatten().long()
    defined = obs.defines_rotamers_for_block_types(pbt, bt_inds)
    assert len(seen_rt) == len(pbt.active_block_types)
    assert len(seen_pbt) >= 2 and defined.shape == bt_inds.shape
