from types import SimpleNamespace

import numpy
import pytest
import torch

import tmol
from tests.scientific.pose import pdb_fragment
from tmol.pack.rotamer._build_rotamers import (
    _chi4_and_kfo_device_tables,
    _kinforest_device_indices,
    _annotate_restype,
    _annotate_packed_block_types,
    _construct_kinforest_for_conformers,
    _construct_scans_for_conformers,
    _exc_cumsum_from_inc_cumsum,
    _measure_pose_dofs,
    _measure_dofs_from_orig_coords,
    _annotate_everything,
    _merge_conformer_samples,
    _calculate_rotamer_coords,
    _get_rotamer_origin_data,
)
from tmol.pack import build_rotamers, FixedAAChiSampler
from tmol.pack.rotamer._chi_sampler import (
    _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler,
)


from tmol import PackedBlockTypes, PoseStackBuilder, PackerTask, PackerPalette
from tmol.pack import SetPackerTask

from tmol.kinematics.compiled._compiled_ops import _forward_only_op

from tmol.utility.tensor._common_operations import _exclusive_cumsum1d, _stretch

from tmol.tests.data import no_termini_pose_stack_from_pdb

from tmol.score import HBondEnergyTerm


def test_measure_pose_dofs(default_database, ubq_pdb, torch_device, dun_sampler):
    """Create single residue kinforests for the original pose and refold."""
    chem_db = default_database.chemical

    poses = pdb_fragment(tmol, ubq_pdb, torch_device, 76)

    fixed_sampler = FixedAAChiSampler()
    samplers = (dun_sampler, fixed_sampler)

    pbt = poses.packed_block_types

    for bt in pbt.active_block_types:
        _annotate_restype(bt, samplers, chem_db)
    _annotate_packed_block_types(pbt)

    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(poses)

    block_type_ind_for_conformer = poses.block_type_ind64.view(-1)
    block_type_ind_for_conformer_np = poses.block_type_ind.view(-1).cpu().numpy()
    n_atoms_for_conformer = pbt.n_atoms[block_type_ind_for_conformer].to(torch.int32)
    n_atoms_offset_for_conformer = poses.block_coord_offset64.view(-1).cpu().numpy()

    nodes, scans, gens = _construct_scans_for_conformers(
        pbt,
        block_type_ind_for_conformer_np,
        n_atoms_for_conformer,
        n_atoms_offset_for_conformer,
    )

    n_atoms_total = poses.max_n_pose_atoms

    rotamer_coords = _calculate_rotamer_coords(
        pbt,
        n_atoms_total,
        orig_kinforest,
        nodes,
        scans,
        gens,
        orig_dofs_kto,
    )

    torch.testing.assert_close(rotamer_coords, poses.coords.view(-1, 3))


def test_inv_kin_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    # steps:
    # - annotate residue types and pbt with kinforests + mainchain fingerprints
    # - construct unified kinforest for measuring internal coordinates out of
    #   the existing residues
    # - reorder the coordinates of the input structure(s)
    # - invoke inverse_kin
    # - create tensor with ideal dofs for rotamers
    # - copy dofs from existing residues for the mainchain fingerprint atoms
    # - assign chi1 dofs to the appropriate atoms
    # - invoke forward_only_kin_op
    # - reindex coordinates

    chem_db = default_database.chemical

    p = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    restype_set = p.packed_block_types.restype_set

    fixed_sampler = FixedAAChiSampler()
    samplers = (dun_sampler, fixed_sampler)

    leu_met_rt_list = [restype_set.restype_map["LEU"][0]] + [
        restype_set.restype_map["MET"][0]
    ]
    pbt = PackedBlockTypes.from_restype_list(
        default_database.chemical,
        restype_set,
        leu_met_rt_list,
        device=torch_device,
    )

    _annotate_restype(leu_met_rt_list[0], samplers, chem_db)
    _annotate_restype(leu_met_rt_list[1], samplers, chem_db)
    _annotate_packed_block_types(pbt)

    leu_rt = leu_met_rt_list[0]
    met_rt = leu_met_rt_list[1]

    # construct an integer tensor with a value concatenated at position 0
    def it(val, arr):
        return torch.tensor(
            numpy.concatenate((numpy.array([val]), arr)),
            dtype=torch.int32,
            device=torch_device,
        )

    met_kt_id = it(-1, met_rt.rotamer_kinforest.id)
    met_kt_doftype = it(0, met_rt.rotamer_kinforest.doftype)
    met_kt_parent = it(0, met_rt.rotamer_kinforest.parent + 1)
    met_kt_frame_x = it(0, met_rt.rotamer_kinforest.frame_x + 1)
    met_kt_frame_y = it(0, met_rt.rotamer_kinforest.frame_y + 1)
    met_kt_frame_z = it(0, met_rt.rotamer_kinforest.frame_z + 1)

    from tmol.kinematics.compiled._compiled_ops import _inverse_kin

    coords = torch.cat(
        (
            torch.zeros((1, 3), dtype=torch.float32, device=torch_device),
            p.coords[0, met_kt_id[1:].to(torch.int64)],
        )
    )

    dofs_orig = _inverse_kin(
        coords,
        met_kt_parent,
        met_kt_frame_x,
        met_kt_frame_y,
        met_kt_frame_z,
        met_kt_doftype,
    )

    dofs_new = torch.cat(
        (
            torch.zeros((1, 9), dtype=torch.float32, device=torch_device),
            torch.tensor(
                leu_rt.rotamer_kinforest.dofs_ideal,
                dtype=torch.float32,
                device=torch_device,
            ),
        )
    )

    dun_sampler_ind = pbt.mc_fingerprints.sampler_mapping[dun_sampler.sampler_name()]
    met_max_fp = pbt.mc_fingerprints.source_fingerprint[1]
    for i in range(pbt.mc_fingerprints.atom_mapping.shape[3]):
        leu_at_i = pbt.mc_fingerprints.atom_mapping[dun_sampler_ind, met_max_fp, 0, i]
        met_at_i = pbt.mc_fingerprints.source_atom_mapping[1, i]
        if leu_at_i >= 0 and met_at_i >= 0:
            leu_ktat_i = leu_rt.rotamer_kinforest.kinforest_idx[leu_at_i]
            met_ktat_i = met_rt.rotamer_kinforest.kinforest_idx[met_at_i]
            dofs_new[leu_ktat_i + 1, :] = dofs_orig[met_ktat_i + 1, :]

    dofs_new[
        leu_rt.rotamer_kinforest.kinforest_idx[leu_rt.atom_to_idx["CB"]] + 1, 3
    ] = numpy.radians(180)
    dofs_new[
        leu_rt.rotamer_kinforest.kinforest_idx[leu_rt.atom_to_idx["CG"]] + 1, 3
    ] = numpy.radians(-60)

    # forward folding; let's build leu on the met's coords
    def _p(t):
        return torch.nn.Parameter(t, requires_grad=False)

    def _t(t):
        return torch.tensor(t, dtype=torch.int32, device=torch_device)

    leu_kinforest = _p(
        torch.stack(
            [
                it(-1, leu_rt.rotamer_kinforest.id),
                it(0, leu_rt.rotamer_kinforest.doftype),
                it(0, leu_rt.rotamer_kinforest.parent + 1),
                it(0, leu_rt.rotamer_kinforest.frame_x + 1),
                it(0, leu_rt.rotamer_kinforest.frame_y + 1),
                it(0, leu_rt.rotamer_kinforest.frame_z + 1),
            ],
            dim=1,
        ).to(torch_device)
    )

    new_coords = _forward_only_op(
        dofs_new,
        _p(_t(leu_rt.rotamer_kinforest.nodes)),
        _p(_t(leu_rt.rotamer_kinforest.scans)),
        _p(torch.tensor(leu_rt.rotamer_kinforest.gens, dtype=torch.int32)),  # CPU!
        leu_kinforest,
    )
    assert new_coords.shape == (leu_rt.n_atoms + 1, 3)

    reordered_coords = torch.zeros(
        (leu_rt.n_atoms, 3), dtype=torch.float32, device=torch_device
    )
    reordered_coords[leu_rt.rotamer_kinforest.id] = new_coords[1:]

    # make sure that the coordinates of the mainchain atoms that should
    # have been "copied" from the original position are in essentially the same
    # position
    for at in ("N", "H", "CA", "HA", "C", "O"):
        at_met = met_rt.atom_to_idx[at]
        at_leu = leu_rt.atom_to_idx[at]
        assert torch.norm(p.coords[0, at_met, :] - reordered_coords[at_leu, :]) < 1e-5


def test_measure_original_dofs(default_database, ubq_pdb, torch_device, dun_sampler):
    chem_db = default_database.chemical

    poses = pdb_fragment(tmol, ubq_pdb, torch_device, 25)

    # restype_set = poses.packed_block_types.restype_set
    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    samplers = (dun_sampler, fixed_sampler)

    pbt = poses.packed_block_types
    for rt in pbt.active_block_types:
        _annotate_restype(rt, samplers, chem_db)
    _annotate_packed_block_types(pbt)

    block_type_ind = poses.block_type_ind.view(-1)
    block_type_ind = block_type_ind[block_type_ind != -1]
    block_type_ind_numpy = block_type_ind.cpu().numpy()
    res_n_atoms = pbt.n_atoms[block_type_ind.to(torch.int64)]
    n_total_atoms = torch.sum(res_n_atoms).item()

    kinforest = _construct_kinforest_for_conformers(
        pbt,
        block_type_ind.cpu().numpy(),
        n_total_atoms,
        res_n_atoms,
        poses.block_coord_offset64.flatten().cpu().numpy(),
        torch_device,
    )

    dofs = _measure_dofs_from_orig_coords(poses.coords.view(-1, 3), kinforest)

    # let's refold and make sure the coordinates are the same?
    # forward folding; let's build leu on the met's coords
    def _p(t):
        return torch.nn.Parameter(t, requires_grad=False)

    kinforest_stacked = _p(
        torch.stack(
            [
                kinforest.id,
                kinforest.doftype,
                kinforest.parent,
                kinforest.frame_x,
                kinforest.frame_y,
                kinforest.frame_z,
            ],
            dim=1,
        ).to(torch_device)
    )
    n_atoms_offset_for_rot = (
        _exclusive_cumsum1d(res_n_atoms).cpu().numpy().astype(numpy.int64)
    )
    nodes, scans, gens = _construct_scans_for_conformers(
        pbt, block_type_ind_numpy, res_n_atoms, n_atoms_offset_for_rot
    )

    new_kin_coords = _forward_only_op(
        dofs,
        _p(torch.tensor(nodes, dtype=torch.int32, device=torch_device)),
        _p(torch.tensor(scans, dtype=torch.int32, device=torch_device)),
        _p(torch.tensor(gens, dtype=torch.int32, device=torch.device("cpu"))),
        kinforest_stacked,
    )

    new_coords = torch.zeros_like(poses.coords).view(-1, 3)
    new_coords[kinforest.id.to(torch.int64)] = new_kin_coords

    # fd no assert?


def test_measure_original_dofs2(default_database, ubq_pdb, torch_device, dun_sampler):
    chem_db = default_database.chemical

    p1 = pdb_fragment(tmol, ubq_pdb, torch_device, 11)
    p2 = pdb_fragment(tmol, ubq_pdb, torch_device, 76)

    poses = PoseStackBuilder.from_poses([p1, p2], device=torch_device)
    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)
    samplers = (dun_sampler, fixed_sampler)

    pbt = poses.packed_block_types
    for rt in pbt.active_block_types:
        _annotate_restype(rt, samplers, chem_db)
    _annotate_packed_block_types(pbt)

    block_type_ind = poses.block_type_ind.view(-1)
    real_block_type_ind = block_type_ind != -1
    block_type_ind = block_type_ind[block_type_ind != -1]
    res_n_atoms = pbt.n_atoms[block_type_ind.to(torch.int64)]
    n_total_atoms = torch.sum(res_n_atoms).item()

    n_poses = poses.coords.shape[0]
    max_n_atoms_per_pose = poses.coords.shape[1]
    max_n_blocks_per_pose = poses.block_coord_offset.shape[1]
    per_pose_offset = max_n_atoms_per_pose * _stretch(
        torch.arange(n_poses, dtype=torch.int64, device=poses.device),
        max_n_blocks_per_pose,
    )
    orig_atom_offset_for_poses_blocks = (
        (
            poses.block_coord_offset64.flatten()[real_block_type_ind]
            + per_pose_offset[real_block_type_ind]
        )
        .cpu()
        .numpy()
    )

    kinforest = _construct_kinforest_for_conformers(
        pbt,
        block_type_ind.cpu().numpy(),
        n_total_atoms,
        res_n_atoms,
        orig_atom_offset_for_poses_blocks,
        torch_device,
    )

    dofs = _measure_dofs_from_orig_coords(poses.coords.view(-1), kinforest)

    # let's refold and make sure the coordinates are the same?
    # forward folding; let's build leu on the met's coords
    def _p(t):
        return torch.nn.Parameter(t, requires_grad=False)

    kinforest_stacked = _p(
        torch.stack(
            [
                kinforest.id,
                kinforest.doftype,
                kinforest.parent,
                kinforest.frame_x,
                kinforest.frame_y,
                kinforest.frame_z,
            ],
            dim=1,
        ).to(torch_device)
    )
    n_atoms_offset_for_rot = (
        _exclusive_cumsum1d(res_n_atoms).cpu().numpy().astype(numpy.int64)
    )

    nodes, scans, gens = _construct_scans_for_conformers(
        pbt, block_type_ind.cpu().numpy(), res_n_atoms, n_atoms_offset_for_rot
    )

    new_kin_coords = _forward_only_op(
        dofs,
        _p(torch.tensor(nodes, dtype=torch.int32, device=torch_device)),
        _p(torch.tensor(scans, dtype=torch.int32, device=torch_device)),
        _p(torch.tensor(gens, dtype=torch.int32, device=torch.device("cpu"))),
        kinforest_stacked,
    )

    new_coords = torch.zeros_like(poses.coords).view(-1, 3)
    new_coords[kinforest.id.to(torch.int64)] = new_kin_coords
    new_coords = new_coords.view(poses.coords.shape)

    for i in range(poses.coords.shape[0]):
        for j in range(poses.block_coord_offset.shape[1]):
            if poses.block_type_ind[i, j] == -1:
                continue
            j_n_atoms = poses.block_type(i, j).n_atoms
            numpy.testing.assert_almost_equal(
                poses.coords[i, j, :j_n_atoms].cpu().numpy(),
                new_coords[i, j, :j_n_atoms].cpu().numpy(),
                decimal=5,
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
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(FixedAAChiSampler())
    task = SetPackerTask.from_packer_task(task)

    pbt = poses.packed_block_types
    names = [bt.name for bt in pbt.active_block_types]
    assert "LEU" in names
    leu_ind = names.index("LEU")
    _annotate_everything(default_database.chemical, tuple(task.conformer_samplers), pbt)

    # Considered types include disallowed alternatives, so locate each LEU row.
    leu_gbts = torch.nonzero(
        (task.cons_bt_block_type == leu_ind) & task.is_cons_bt_allowed,
        as_tuple=True,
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

    # Each destination has 19 atoms. Sources have their original residue sizes.
    def backbone(bt):
        return [
            bt.rotamer_kinforest.kinforest_idx[bt.atom_to_idx[name]]
            for name in ("N", "H", "CA", "HA", "C", "O")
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
    dst, src = _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(**args)
    numpy.testing.assert_equal(dst_gold.ravel(), dst.cpu().numpy())
    numpy.testing.assert_equal(src_gold.ravel(), src.cpu().numpy())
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

    def host_copy(*args, **kwargs):
        raise AssertionError("DOF-copy indexing must stay on the tensor device")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", host_copy)
        result = _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(**args)
    for actual, all_rows in zip(result, full, strict=True):
        expected = all_rows.reshape(10, 6)[selection].reshape(-1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    pbt = args["poses"].packed_block_types
    _, indices = _chi4_and_kfo_device_tables(pbt, torch_device)
    assert indices is _kinforest_device_indices(pbt, torch_device)


def test_empty_selection_needs_no_pose_annotations(torch_device):
    empty = torch.empty(0, dtype=torch.int64, device=torch_device)
    dst, src = _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(
        None, None, "unused", empty, empty, empty, empty.int(), empty.int(), empty
    )
    assert dst is empty and src is empty


def test_no_retained_regions_produce_an_empty_plan(torch_device):
    pbt = SimpleNamespace(
        mc_fingerprints=SimpleNamespace(atom_mapping=torch.empty(0, 0, 1, 0))
    )
    pose = SimpleNamespace(packed_block_types=pbt)
    row = torch.zeros(1, dtype=torch.int64, device=torch_device)
    dst, src = _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(
        pose, None, "unused", row, row, row, row.int(), row.int(), row
    )
    assert dst.numel() == src.numel() == 0
    assert dst.device == src.device == torch_device


def test_create_dof_inds_to_copy_from_orig_to_rotamers2(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    p = pdb_fragment(tmol, ubq_pdb, torch_device, 6)
    poses = PoseStackBuilder.from_poses([p] * 3, device=torch_device)
    # restype_set = poses.packed_block_types.restype_set
    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)

    samplers = tuple(task.conformer_samplers)
    pbt = poses.packed_block_types
    _annotate_everything(default_database.chemical, samplers, pbt)

    gbt_for_rot = task.allowed_cons_bt.repeat_interleave(2)
    block_type_ind_for_rot = task.cons_bt_block_type[gbt_for_rot]
    assert gbt_for_rot.numel() == 36
    conf_inds_for_dun_sampler = torch.arange(36, dtype=torch.int64, device=torch_device)
    sampler_n_rots_for_gbt = torch.zeros_like(
        task.cons_bt_block_type, dtype=torch.int32
    )
    sampler_n_rots_for_gbt[task.allowed_cons_bt] = 2
    sampler_gbt_for_rotamer = gbt_for_rot.to(torch.int32)

    n_dof_atoms_offset_for_rot = _exclusive_cumsum1d(
        pbt.n_atoms[block_type_ind_for_rot]
    )

    dst, src = _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler(
        poses,
        task,
        dun_sampler.sampler_name(),
        gbt_for_rot,
        block_type_ind_for_rot,
        conf_inds_for_dun_sampler,
        sampler_n_rots_for_gbt,
        sampler_gbt_for_rotamer,
        n_dof_atoms_offset_for_rot,
    )

    src = src.cpu().numpy()
    dst = dst.cpu().numpy()

    n_src = src.shape[0]
    n_dst = dst.shape[0]
    assert n_src == n_dst

    n_dofs_per_pose = n_src // 3
    assert 3 * n_dofs_per_pose == n_src

    n_ats_per_pose = torch.sum(
        pbt.n_atoms[poses.block_type_ind[0].to(torch.int64)]
    ).item()
    n_rot_ats_per_pose = torch.sum(pbt.n_atoms[block_type_ind_for_rot[:12]]).item()

    src0 = src[:n_dofs_per_pose]
    src1 = src[n_dofs_per_pose : 2 * n_dofs_per_pose]
    src2 = src[2 * n_dofs_per_pose : 3 * n_dofs_per_pose]

    dst0 = dst[:n_dofs_per_pose]
    dst1 = dst[n_dofs_per_pose : 2 * n_dofs_per_pose]
    dst2 = dst[2 * n_dofs_per_pose : 3 * n_dofs_per_pose]

    numpy.testing.assert_equal(src0 - 1, src1 - 1 - n_ats_per_pose)
    numpy.testing.assert_equal(src0 - 1, src2 - 1 - 2 * n_ats_per_pose)

    numpy.testing.assert_equal(dst0 - 1, dst1 - 1 - n_rot_ats_per_pose)
    numpy.testing.assert_equal(dst0 - 1, dst2 - 1 - 2 * n_rot_ats_per_pose)


def test_score_lots_of_rotamers(
    default_database, ubq_pdb, torch_device, dun_sampler
):  # noqa: C901
    n_poses = 2

    p = no_termini_pose_stack_from_pdb(
        ubq_pdb, torch_device, residue_start=1, residue_end=14
    )

    poses = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)

    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)

    poses, rotamer_set = build_rotamers(poses, task, default_database.chemical)
    numpy.testing.assert_array_less(
        rotamer_set.block_type_ind_for_rot.cpu().numpy(),
        len(poses.packed_block_types.active_block_types),
    )

    n_poses = rotamer_set.n_rots_for_pose.shape[0]

    rot_coords = rotamer_set.coords
    rot_coord_offset = rotamer_set.coord_offset_for_rot

    energy_term = HBondEnergyTerm(default_database, device=torch_device)
    for bt in poses.packed_block_types.active_block_types:
        energy_term.setup_block_type(bt)
    energy_term.setup_packed_block_types(poses.packed_block_types)
    energy_term.setup_poses(poses)

    rotamer_scorer = energy_term.render_rotamer_scoring_module(poses, rotamer_set)

    coords = torch.nn.Parameter(rotamer_set.coords.clone())
    sparse_scores = rotamer_scorer.forward_split(rot_coords).coalesce()

    def copy_rot_xyz(
        pose_stack,
        rotamer_set,
        rotamer_ind,
        TEMP_ROT_COORDS,
        TEMP_ROT_COORD_OFFSET,
        pose_block_inds,
    ):  # TODO
        block_ind = rotamer_set.block_ind_for_rot[rotamer_ind]
        pose_ind = rotamer_set.pose_for_rot[rotamer_ind]
        coord_offset = pose_stack.block_coord_offset[pose_ind, block_ind]
        block_type = pose_stack.block_type_ind[pose_ind, block_ind]
        n_atoms = pose_stack.packed_block_types.n_atoms[block_type]
        for i in range(n_atoms):
            pose_stack.coords[pose_ind, coord_offset + i] = TEMP_ROT_COORDS[
                TEMP_ROT_COORD_OFFSET[rotamer_ind] + i
            ]
        pose_block_inds.append((int(pose_ind), int(block_ind)))

    torch.set_printoptions(threshold=10000)
    nz_vals = sparse_scores.values() != 0
    rot_scores = sparse_scores.values()[nz_vals]
    rot_inds = sparse_scores.indices()[:, nz_vals]

    rots_to_sub = [16, 35, 56, 63, 67, 84]
    pbs = []
    for rot in rots_to_sub:
        copy_rot_xyz(poses, rotamer_set, rot, rot_coords, rot_coord_offset, pbs)
    rots_to_pb = {rot: (pose, block) for rot, (pose, block) in zip(rots_to_sub, pbs)}

    # now let's keep track of the scores we expect to see in the output pose
    rot_scores_for_pose = {}
    for i in range(rot_scores.shape[0]):
        rot1_ind = int(rot_inds[1, i].item())
        rot2_ind = int(rot_inds[2, i].item())
        if rot1_ind in rots_to_pb and rot2_ind in rots_to_pb:
            p1, b1 = rots_to_pb[rot1_ind]
            p2, b2 = rots_to_pb[rot2_ind]
            assert p1 == p2
            rot_scores_for_pose[(p1, b1, b2)] = float(rot_scores[i].item())

    pose_scorer = energy_term.render_block_pair_scoring_module(poses)
    coords = torch.nn.Parameter(poses.coords.clone())
    block_scores = pose_scorer(coords).sum(dim=0)

    for i in range(block_scores.shape[0]):
        for j in range(block_scores.shape[1]):
            for k in range(block_scores.shape[2]):
                pose_ind = i
                block1_ind = j
                block2_ind = k
                if (pose_ind, block1_ind, block2_ind) in rot_scores_for_pose:
                    numpy.testing.assert_allclose(
                        rot_scores_for_pose[(pose_ind, block1_ind, block2_ind)],
                        float(block_scores[0, i, j, k].item()),
                    )


def test_create_dofs_for_many_rotamers(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    n_poses = 6

    p = pdb_fragment(tmol, ubq_pdb, torch_device, 76)
    poses = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)
    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)
    chem_db = default_database.chemical

    ###########################################
    # Now the contents of build rotamers right
    # up to the coordinate calc
    ###########################################
    # Step 1
    samplers = tuple(task.conformer_samplers)
    pbt = poses.packed_block_types

    # Step 2
    _annotate_everything(chem_db, samplers, pbt)

    # Step 3
    gbt_block_type_ind = task.cons_bt_block_type.cpu().numpy().astype(numpy.int32)

    # Step 4
    conformer_samples = [
        sampler.create_samples_for_poses(poses, task) for sampler in samplers
    ]

    # Step 5
    (
        n_rots_for_gbt,
        sampler_for_conformer,
        gbt_for_conformer,
        conformer_built_by_sampler,
        new_ind_for_sampler_rotamer,
    ) = _merge_conformer_samples(conformer_samples)

    def _t(t, dtype):
        return torch.tensor(t, dtype=dtype, device=pbt.device)

    gbt_for_conformer_np = gbt_for_conformer.cpu().numpy()

    gbt_for_conformer_torch = _t(gbt_for_conformer, torch.int64)

    # apl: I hope to have fixed that
    # fd NOTE: THIS CODE FAILS IF n_rots_for_gbt CONTAINS 0s
    # assert 0 not in n_rots_for_gbt

    # gbt_for_rot = torch.zeros(n_conformers, dtype=torch.int64, device=poses.device)
    # gbt_for_rot[n_rots_for_gbt_cumsum[:-1]] = 1
    # gbt_for_rot = torch.cumsum(gbt_for_rot, dim=0).cpu().numpy()

    block_type_ind_for_conformer = gbt_block_type_ind[gbt_for_conformer_np]
    block_type_ind_for_conformer_torch = _t(block_type_ind_for_conformer, torch.int64)

    n_atoms_for_conformer = pbt.n_atoms[block_type_ind_for_conformer_torch]
    n_atoms_offset_for_conformer = torch.cumsum(n_atoms_for_conformer, dim=0)
    n_atoms_offset_for_conformer = n_atoms_offset_for_conformer.cpu().numpy()
    n_atoms_total = n_atoms_offset_for_conformer[-1].item()
    n_atoms_offset_for_conformer = _exc_cumsum_from_inc_cumsum(
        n_atoms_offset_for_conformer
    )
    n_atoms_offset_for_conformer_torch = _t(n_atoms_offset_for_conformer, torch.int64)

    # Step 7
    conformer_kinforest = _construct_kinforest_for_conformers(
        pbt,
        block_type_ind_for_conformer,
        n_atoms_total,
        torch.tensor(n_atoms_for_conformer, dtype=torch.int32),
        n_atoms_offset_for_conformer,
        pbt.device,
    )
    assert conformer_kinforest is not None

    nodes, scans, gens = _construct_scans_for_conformers(
        pbt,
        block_type_ind_for_conformer,
        n_atoms_for_conformer,
        n_atoms_offset_for_conformer,
    )

    # Step 8 & 9
    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(poses)

    # Step 9a
    conf_dofs_kto = torch.zeros(
        (n_atoms_total + 1, 9), dtype=torch.float32, device=pbt.device
    )
    conf_dofs_kto[1:] = torch.tensor(
        pbt.rotamer_kinforest.dofs_ideal[block_type_ind_for_conformer].reshape((-1, 9))[
            pbt.atom_is_real[block_type_ind_for_conformer].reshape(-1) != 0
        ],
        dtype=torch.float32,
        device=pbt.device,
    )

    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(
            poses,
            task,
            orig_kinforest,
            orig_dofs_kto,
            gbt_for_conformer_torch,
            block_type_ind_for_conformer_torch,
            n_atoms_offset_for_conformer_torch,
            conformer_built_by_sampler[i],
            new_ind_for_sampler_rotamer[i],
            conformer_samples[i][0],
            conformer_samples[i][1],
            conformer_samples[i][2],
            conf_dofs_kto,
        )

    ###########################################
    # ok, now let's make sure that rot_dofs_kto
    # is a perfect copy from beginning to end
    ###########################################

    rot_dofs_kto = conf_dofs_kto.cpu().numpy()
    n_rot_atoms = rot_dofs_kto.shape[0] - 1

    # all the rotamers should be the same on all n_poses copies of ubq
    # there's going to be one extra atom for the root
    n_rot_atoms_per_pose = n_rot_atoms // n_poses
    assert n_rot_atoms_per_pose * n_poses == n_rot_atoms

    for i in range(1, n_poses):
        numpy.testing.assert_almost_equal(
            rot_dofs_kto[1 : n_rot_atoms_per_pose + 1],
            rot_dofs_kto[
                (n_rot_atoms_per_pose * i + 1) : (n_rot_atoms_per_pose * (i + 1) + 1)
            ],
            decimal=5,
        )


def test_new_rotamer_building_logic1(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    n_poses = 6
    p = pdb_fragment(tmol, ubq_pdb, torch_device, 76)
    poses = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)

    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)

    chem_db = default_database.chemical
    ###########################################
    # Now the contents of build rotamers right
    ###########################################

    # Step 1
    samplers = tuple(task.conformer_samplers)
    pbt = poses.packed_block_types

    # Step 2
    _annotate_everything(chem_db, samplers, pbt)

    # Step 3
    gbt_block_type_ind = task.cons_bt_block_type.cpu().numpy().astype(numpy.int32)

    # Step 4
    conformer_samples = [
        sampler.create_samples_for_poses(poses, task) for sampler in samplers
    ]

    # Step 5
    (
        n_rots_for_gbt,
        sampler_for_conformer,
        gbt_for_conformer,
        conformer_built_by_sampler,
        new_ind_for_sampler_rotamer,
    ) = _merge_conformer_samples(conformer_samples)

    def _t(t, dtype):
        return torch.tensor(t, dtype=dtype, device=pbt.device)

    gbt_for_conformer_np = gbt_for_conformer.cpu().numpy()

    gbt_for_conformer_torch = _t(gbt_for_conformer, torch.int64)

    block_type_ind_for_conformer = gbt_block_type_ind[gbt_for_conformer_np]
    block_type_ind_for_conformer_torch = _t(block_type_ind_for_conformer, torch.int64)

    n_atoms_for_conformer = pbt.n_atoms[block_type_ind_for_conformer_torch]
    n_atoms_offset_for_conformer = torch.cumsum(n_atoms_for_conformer, dim=0)
    n_atoms_offset_for_conformer = n_atoms_offset_for_conformer.cpu().numpy()
    n_atoms_total = n_atoms_offset_for_conformer[-1].item()
    n_atoms_offset_for_conformer = _exc_cumsum_from_inc_cumsum(
        n_atoms_offset_for_conformer
    )
    n_atoms_offset_for_conformer_torch = _t(n_atoms_offset_for_conformer, torch.int64)

    # Step 7
    conformer_kinforest = _construct_kinforest_for_conformers(
        pbt,
        block_type_ind_for_conformer,
        n_atoms_total,
        torch.tensor(n_atoms_for_conformer, dtype=torch.int32),
        n_atoms_offset_for_conformer,
        pbt.device,
    )

    nodes, scans, gens = _construct_scans_for_conformers(
        pbt,
        block_type_ind_for_conformer,
        n_atoms_for_conformer,
        n_atoms_offset_for_conformer,
    )

    # Step 8 & 9
    orig_kinforest, orig_dofs_kto = _measure_pose_dofs(poses)

    # Step 9a
    conf_dofs_kto = torch.zeros(
        (n_atoms_total + 1, 9), dtype=torch.float32, device=pbt.device
    )
    conf_dofs_kto[1:] = torch.tensor(
        pbt.rotamer_kinforest.dofs_ideal[block_type_ind_for_conformer].reshape((-1, 9))[
            pbt.atom_is_real[block_type_ind_for_conformer].reshape(-1) != 0
        ],
        dtype=torch.float32,
        device=pbt.device,
    )

    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(
            poses,
            task,
            orig_kinforest,
            orig_dofs_kto,
            gbt_for_conformer_torch,
            block_type_ind_for_conformer_torch,
            n_atoms_offset_for_conformer_torch,
            conformer_built_by_sampler[i],
            new_ind_for_sampler_rotamer[i],
            conformer_samples[i][0],
            conformer_samples[i][1],
            conformer_samples[i][2],
            conf_dofs_kto,
        )

    rotamer_coords = _calculate_rotamer_coords(
        pbt,
        n_atoms_total,
        conformer_kinforest,
        nodes,
        scans,
        gens,
        conf_dofs_kto,
    )
    (
        n_rots_for_pose,
        rot_offset_for_pose,
        n_rots_for_block,
        rot_offset_for_block,
        pose_for_rot,
        block_ind_for_rot,
    ) = _get_rotamer_origin_data(task, gbt_for_conformer_torch)

    assert rotamer_coords is not None


def test_new_rotamer_building_logic2(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    n_poses = 6
    p = pdb_fragment(tmol, ubq_pdb, torch_device, 76)
    poses = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)

    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)
    chem_db = default_database.chemical
    ###########################################

    poses, rotamer_set = build_rotamers(poses, task, chem_db)


def test_new_rotamer_building_logic3(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    n_poses = 6
    p = pdb_fragment(tmol, ubq_pdb, torch_device, 76)
    poses = PoseStackBuilder.from_poses([p] * n_poses, device=torch_device)

    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()

    residues_to_fix = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 7),
        (0, 8),
        (0, 9),
        (0, 10),
        (0, 11),
        (0, 12),
        (0, 15),
        (0, 16),
        (0, 17),
        (0, 18),
        (0, 20),
        (0, 21),
        (0, 22),
        (0, 23),
        (0, 24),
        (0, 25),
        (0, 26),
        (0, 27),
        (1, 18),
        (1, 31),
        (1, 52),
    ]
    for pose, res in residues_to_fix:
        task.per_block_is_block_type_allowed[pose, res, :] = False

    fixed_sampler = FixedAAChiSampler()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(fixed_sampler)
    task = SetPackerTask.from_packer_task(task)

    chem_db = default_database.chemical
    ###########################################

    poses, rotamer_set = build_rotamers(poses, task, chem_db)

    for p, r in residues_to_fix:
        # first rotamer for block will also be the block's only rotamer
        current_rot = rotamer_set.rot_offset_for_block[p][r]
        current_rot_offset = rotamer_set.coord_offset_for_rot[current_rot]
        current_rot_blocktype = rotamer_set.block_type_ind_for_rot[current_rot]
        current_rot_pose = rotamer_set.pose_for_rot[current_rot]
        assert current_rot_pose == p
        current_rot_block = rotamer_set.block_ind_for_rot[current_rot]
        assert current_rot_block == r
        current_rot_n_atoms = poses.packed_block_types.n_atoms[current_rot_blocktype]
        assert current_rot_blocktype == poses.block_type_ind[p, r]

        pose_stack_coord_offset = poses.block_coord_offset64[p, r]

        torch.testing.assert_close(
            poses.coords[
                p,
                pose_stack_coord_offset : (
                    pose_stack_coord_offset + current_rot_n_atoms
                ),
            ],
            rotamer_set.coords[
                (current_rot_offset) : (current_rot_offset + current_rot_n_atoms), :
            ],
            atol=1e-3,
            rtol=1e-5,
        )
