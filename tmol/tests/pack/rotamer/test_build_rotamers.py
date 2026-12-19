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
from tmol.pack import FixedAAChiSampler
from tmol.pack.rotamer._chi_sampler import (
    _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler,
)


from tmol import PackedBlockTypes, PoseStackBuilder, PackerTask, PackerPalette
from tmol.pack import SetPackerTask

from tmol.kinematics.compiled._compiled_ops import _forward_only_op

from tmol.utility.tensor._common_operations import _exclusive_cumsum1d

from tmol.tests.data import no_termini_pose_stack_from_pdb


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


@pytest.mark.parametrize("lengths", [(25,), (11, 76)], ids=["single", "padded"])
def test_measure_original_dofs(
    lengths, default_database, ubq_pdb, torch_device, dun_sampler
):
    """Refold every real atom with the original pose offsets and compact scan offsets."""
    fragments = [pdb_fragment(tmol, ubq_pdb, torch_device, n) for n in lengths]
    poses = (
        fragments[0]
        if len(fragments) == 1
        else PoseStackBuilder.from_poses(fragments, device=torch_device)
    )
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(FixedAAChiSampler())
    if len(fragments) > 1:
        task = SetPackerTask.from_packer_task(task)

    pbt = poses.packed_block_types
    samplers = tuple(task.conformer_samplers)
    for rt in pbt.active_block_types:
        _annotate_restype(rt, samplers, default_database.chemical)
    _annotate_packed_block_types(pbt)

    real = poses.block_type_ind != -1
    types = poses.block_type_ind[real]
    n_atoms = pbt.n_atoms[types.long()]
    starts = (
        torch.arange(poses.n_poses, device=poses.device)[:, None]
        * poses.max_n_pose_atoms
    )
    offsets = (poses.block_coord_offset64 + starts)[real]
    types = types.cpu().numpy()
    forest = _construct_kinforest_for_conformers(
        pbt, types, n_atoms.sum().item(), n_atoms, offsets.cpu().numpy(), torch_device
    )
    coords = poses.coords.view(-1, 3)
    dofs = _measure_dofs_from_orig_coords(
        coords if len(fragments) == 1 else coords.flatten(), forest
    )
    nodes, scans, gens = _construct_scans_for_conformers(
        pbt, types, n_atoms, _exclusive_cumsum1d(n_atoms).long().cpu().numpy()
    )
    stacked = torch.stack(
        (
            forest.id,
            forest.doftype,
            forest.parent,
            forest.frame_x,
            forest.frame_y,
            forest.frame_z,
        ),
        dim=1,
    )
    refolded = _forward_only_op(
        dofs,
        torch.as_tensor(nodes, dtype=torch.int32, device=torch_device),
        torch.as_tensor(scans, dtype=torch.int32, device=torch_device),
        torch.as_tensor(gens, dtype=torch.int32, device="cpu"),
        stacked,
    )
    # Skip the virtual root and check the full packed range of every block.
    ids = forest.id[1:].long()
    expected = torch.repeat_interleave(
        offsets - _exclusive_cumsum1d(n_atoms), n_atoms.long()
    )
    expected += torch.arange(len(ids), device=poses.device)
    torch.testing.assert_close(ids.sort().values, expected)
    numpy.testing.assert_almost_equal(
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


@pytest.fixture
def repeated_rotamers(default_database, ubq_pdb, torch_device, dun_sampler):
    """Assemble the six identical forests independently of build_rotamers."""
    p = pdb_fragment(tmol, ubq_pdb, torch_device, 76)
    poses = PoseStackBuilder.from_poses([p] * 6, device=torch_device)
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(FixedAAChiSampler())
    task = SetPackerTask.from_packer_task(task)
    samplers = tuple(task.conformer_samplers)
    pbt = poses.packed_block_types
    _annotate_everything(default_database.chemical, samplers, pbt)
    samples = [s.create_samples_for_poses(poses, task) for s in samplers]
    _, _, owners, built, indices = _merge_conformer_samples(samples)
    owners = owners.long()
    types = task.cons_bt_block_type[owners].long()
    counts = pbt.n_atoms[types]
    cumulative = counts.cumsum(0)
    total = cumulative[-1].item()
    offsets = _exc_cumsum_from_inc_cumsum(cumulative.cpu().numpy())
    host_types = types.int().cpu().numpy()
    forest = _construct_kinforest_for_conformers(
        pbt, host_types, total, counts.int(), offsets, pbt.device
    )
    assert forest is not None
    scans = _construct_scans_for_conformers(pbt, host_types, counts, offsets)
    orig_forest, orig_dofs = _measure_pose_dofs(poses)
    # Row zero belongs to the virtual root.
    dofs = torch.zeros((total + 1, 9), dtype=torch.float32, device=pbt.device)
    dofs[1:] = pbt.rotamer_kinforest.dofs_ideal[types][pbt.atom_is_real[types] != 0]
    starts = torch.as_tensor(offsets, device=pbt.device, dtype=torch.int64)
    for i, sampler in enumerate(samplers):
        sampler.fill_dofs_for_samples(
            poses,
            task,
            orig_forest,
            orig_dofs,
            owners,
            types,
            starts,
            built[i],
            indices[i],
            *samples[i],
            dofs,
        )
    return SimpleNamespace(
        poses=poses, task=task, owners=owners, forest=forest, scans=scans, dofs=dofs
    )


def test_create_dofs_for_many_rotamers(repeated_rotamers):
    batch = repeated_rotamers
    dofs = batch.dofs[1:].cpu().numpy()
    assert len(dofs) % batch.poses.n_poses == 0
    first, *copies = numpy.split(dofs, batch.poses.n_poses)
    for copy in copies:
        numpy.testing.assert_almost_equal(first, copy, decimal=5)


def test_rotamer_coordinates_and_origins(repeated_rotamers):
    batch = repeated_rotamers
    total = len(batch.dofs) - 1
    coords = _calculate_rotamer_coords(
        batch.poses.packed_block_types, total, batch.forest, *batch.scans, batch.dofs
    )
    counts, starts, per_block, offsets, poses, blocks = _get_rotamer_origin_data(
        batch.task, batch.owners
    )
    assert coords is not None
    assert coords.shape == (total, 3)
    assert torch.isfinite(coords).all()
    torch.testing.assert_close(
        poses.long(), batch.task.cons_bt_pose[batch.owners].long()
    )
    torch.testing.assert_close(
        blocks.long(), batch.task.cons_bt_block[batch.owners].long()
    )
    torch.testing.assert_close(counts, per_block.sum(1).to(counts.dtype))
    torch.testing.assert_close(starts, _exclusive_cumsum1d(counts))
    torch.testing.assert_close(
        offsets.flatten(), _exclusive_cumsum1d(per_block.flatten())
    )
