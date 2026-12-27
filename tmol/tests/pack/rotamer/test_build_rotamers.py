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
    _measure_pose_dofs,
    _measure_dofs_from_orig_coords,
    _annotate_everything,
    _merge_conformer_samples,
    _calculate_rotamer_coords,
    _get_rotamer_origin_data,
)
from tmol.pack import FixedAAChiSampler
from tmol.pack.rotamer._samplers import (
    _create_dof_inds_to_copy_from_orig_to_rotamers_for_sampler,
)


from tmol import PackedBlockTypes, PoseStackBuilder, PackerTask, PackerPalette
from tmol.pack import SetPackerTask

from tmol.kinematics.compiled._compiled_ops import _forward_with_ht_op

from tmol_core.array import exclusive_cumsum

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

    new_coords = _forward_with_ht_op(
        dofs_new,
        _p(_t(leu_rt.rotamer_kinforest.nodes)),
        _p(_t(leu_rt.rotamer_kinforest.scans)),
        _p(torch.tensor(leu_rt.rotamer_kinforest.gens, dtype=torch.int32)),  # CPU!
        leu_kinforest,
    )[0]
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
        pbt, types, n_atoms, exclusive_cumsum(n_atoms).long().cpu().numpy()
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
    refolded = _forward_with_ht_op(
        dofs,
        torch.as_tensor(nodes, dtype=torch.int32, device=torch_device),
        torch.as_tensor(scans, dtype=torch.int32, device=torch_device),
        torch.as_tensor(gens, dtype=torch.int32, device="cpu"),
        stacked,
    )[0]
    # Skip the virtual root and check the full packed range of every block.
    ids = forest.id[1:].long()
    expected = torch.repeat_interleave(
        offsets - exclusive_cumsum(n_atoms), n_atoms.long()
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

    n_dof_atoms_offset_for_rot = exclusive_cumsum(pbt.n_atoms[block_type_ind_for_rot])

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
    starts, total = exclusive_cumsum(counts.long(), return_totals=True)
    total = total.item()
    offsets = starts.cpu().numpy()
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
    torch.testing.assert_close(starts, exclusive_cumsum(counts))
    torch.testing.assert_close(offsets.flatten(), exclusive_cumsum(per_block.flatten()))


def test_conjugated_sampler_fingerprint_cache_reuse(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    from tmol.pack.rotamer._samplers import ConjugatedChiSampler
    from tmol_core.pack import fingerprint as fp_mod

    chem_db = default_database.chemical
    poses = pdb_fragment(tmol, ubq_pdb, torch_device, 12)
    pbt = poses.packed_block_types
    samplers = (
        dun_sampler,
        ConjugatedChiSampler(library_sampler=dun_sampler),
    )

    _annotate_everything(chem_db, samplers, pbt)
    first_fp = pbt.mc_fingerprints
    key = fp_mod._packing_annotation_key(
        chem_db, samplers, (type(dun_sampler), ConjugatedChiSampler)
    )
    assert key is not None

    # Second annotation with identical samplers and database must hit the cache.
    _annotate_everything(chem_db, samplers, pbt)
    assert pbt.mc_fingerprints is first_fp


def test_device_conformer_layout_matches_host(
    default_database, ubq_pdb, torch_device, dun_sampler
):
    from tmol.pack.rotamer._build_rotamers import _prepare_conformer_layout_device
    from tmol_core.pack.conformer_layout import prepare_conformer_layout

    poses = pdb_fragment(tmol, ubq_pdb, torch_device, 20)
    pbt = poses.packed_block_types
    _annotate_everything(default_database.chemical, (dun_sampler,), pbt)
    n_atoms_by_type = numpy.asarray(
        [rt.n_atoms for rt in pbt.active_block_types], dtype=numpy.int32
    )

    for types_np in (
        numpy.empty((0,), dtype=numpy.int64),
        poses.block_type_ind.reshape(-1).cpu().numpy().astype(numpy.int64),
        numpy.tile(
            poses.block_type_ind.reshape(-1).cpu().numpy().astype(numpy.int64), 4
        ),
    ):
        types_np = types_np[types_np >= 0]
        host = prepare_conformer_layout(
            pbt.rotamer_kinforest, pbt.max_n_atoms, n_atoms_by_type, types_np
        )
        bt_dev = torch.as_tensor(types_np, dtype=torch.int64, device=torch_device)
        (
            n_atoms,
            offsets,
            total,
            forest,
            nodes,
            scans,
            gens,
            ideal_indices,
        ) = _prepare_conformer_layout_device(pbt, bt_dev)
        assert total == host.total
        assert gens.device.type == "cpu"
        assert gens.dtype == torch.int32
        numpy.testing.assert_array_equal(n_atoms.cpu().numpy(), host.n_atoms)
        numpy.testing.assert_array_equal(offsets.cpu().numpy(), host.offsets)
        numpy.testing.assert_array_equal(forest.cpu().numpy(), host.forest)
        numpy.testing.assert_array_equal(nodes.cpu().numpy(), host.nodes)
        numpy.testing.assert_array_equal(scans.cpu().numpy(), host.scans)
        numpy.testing.assert_array_equal(gens.numpy(), host.gens)
        numpy.testing.assert_array_equal(
            ideal_indices.cpu().numpy(), host.ideal_indices
        )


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
    from pathlib import Path
    from tmol.pack import build_rotamers
    from tmol_core.relax import default_relax_task_operation

    data_path = Path(tmol.__file__).resolve().parent / "tests" / "data" / rel_path
    cpu_dev = torch.device("cpu")
    pose_cpu, ctx_cpu = tmol.pose_stack_from_file(
        str(data_path), device=cpu_dev, return_context=True, **load_kwargs
    )
    pose_dev, ctx_dev = tmol.pose_stack_from_file(
        str(data_path), device=torch_device, return_context=True, **load_kwargs
    )
    sfxn_cpu = tmol.beta2016_score_function(ctx_cpu.parameter_database, device=cpu_dev)
    sfxn_dev = tmol.beta2016_score_function(
        ctx_dev.parameter_database, device=torch_device
    )
    task_cpu = PackerTask(pose_cpu, PackerPalette())
    default_relax_task_operation(pose_cpu, sfxn_cpu)(task_cpu)
    task_dev = PackerTask(pose_dev, PackerPalette())
    default_relax_task_operation(pose_dev, sfxn_dev)(task_dev)
    _, rot_cpu = build_rotamers(
        pose_cpu,
        SetPackerTask.from_packer_task(task_cpu),
        ctx_cpu.parameter_database.chemical,
    )
    _, rot_dev = build_rotamers(
        pose_dev,
        SetPackerTask.from_packer_task(task_dev),
        ctx_dev.parameter_database.chemical,
    )
    for field in (
        "block_type_ind_for_rot",
        "coord_offset_for_rot",
        "n_rots_for_block",
        "rot_offset_for_block",
        "n_rots_for_pose",
        "rot_offset_for_pose",
        "pose_for_rot",
        "block_ind_for_rot",
    ):
        numpy.testing.assert_array_equal(
            getattr(rot_dev, field).cpu().numpy(),
            getattr(rot_cpu, field).cpu().numpy(),
        )
    torch.testing.assert_close(
        rot_dev.coords.cpu(), rot_cpu.coords.cpu(), rtol=1e-4, atol=1e-4
    )


def test_rotamer_device_caches_cuda_cross_stream_wait(
    default_database, ubq_pdb, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for cross-stream readiness test")
    from tests.scientific.pack.groups import group_pose
    from tmol.pack.rotamer._build_rotamers import _rotamer_kinforest_device_tables
    from tmol.pack.rotamer._samplers import ConjugatedChiSampler

    waits = []
    orig_wait = torch.cuda.Stream.wait_event

    def record_wait(stream, event):
        waits.append((stream, event))
        return orig_wait(stream, event)

    monkeypatch.setattr(torch.cuda.Stream, "wait_event", record_wait)

    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    poses = pdb_fragment(tmol, ubq_pdb, cuda_dev, 8)
    pbt = poses.packed_block_types
    _annotate_everything(default_database.chemical, (FixedAAChiSampler(),), pbt)

    producer = torch.cuda.Stream(device=cuda_dev)
    consumer = torch.cuda.Stream(device=cuda_dev)

    with torch.cuda.stream(producer):
        tables_prod = _rotamer_kinforest_device_tables(pbt, cuda_dev)
    with torch.cuda.stream(consumer):
        tables_cons = _rotamer_kinforest_device_tables(pbt, cuda_dev)
        observed = tables_cons[0].clone()
        done = torch.cuda.Event()
        done.record(consumer)
    done.synchronize()
    assert tables_cons is tables_prod
    readiness = next(event for stream, event in waits if stream == producer)
    assert (consumer, readiness) in waits
    assert observed.shape == tables_prod[0].shape

    waits.clear()
    g_pose, _ = group_pose("lys_biotin_1bdo", cuda_dev)
    g_pbt = g_pose.packed_block_types
    sampler = ConjugatedChiSampler()
    group, _, _ = sampler.group_conformers(g_pose)[0]
    bt_tuple = tuple(g_pose.block_type_ind[group.pose, list(group.blocks)].tolist())
    rot_kf, _ = sampler._group_kinforest(g_pose, group, block_type_tuple=bt_tuple)
    key = (bt_tuple, group.links)

    with torch.cuda.stream(producer):
        kf_prod = ConjugatedChiSampler._group_device_kinforest(
            g_pbt, key, rot_kf, cuda_dev
        )
    with torch.cuda.stream(consumer):
        kf_cons = ConjugatedChiSampler._group_device_kinforest(
            g_pbt, key, rot_kf, cuda_dev
        )
        observed_id = kf_cons[1].clone()
        done2 = torch.cuda.Event()
        done2.record(consumer)
    done2.synchronize()
    assert kf_cons is kf_prod
    readiness2 = next(event for stream, event in waits if stream == producer)
    assert (consumer, readiness2) in waits
    assert observed_id.shape == kf_prod[1].shape

    # Verify consumer stream lifetime protection (record_stream) when owner is dropped
    # before a delayed consumer copy finishes and producer allocates new storage.
    import gc

    p_life = pdb_fragment(tmol, ubq_pdb, cuda_dev, 12)
    pbt_life = p_life.packed_block_types
    _annotate_everything(default_database.chemical, (FixedAAChiSampler(),), pbt_life)
    with torch.cuda.stream(producer):
        prod_t = _rotamer_kinforest_device_tables(pbt_life, cuda_dev)
        expected_fields = prod_t[0].clone()
    with torch.cuda.stream(consumer):
        cons_t = _rotamer_kinforest_device_tables(pbt_life, cuda_dev)
        torch.cuda._sleep(50_000_000)
        copied_fields = cons_t[0].clone()
        done_life = torch.cuda.Event()
        done_life.record(consumer)
    del p_life, pbt_life, prod_t, cons_t
    gc.collect()
    with torch.cuda.stream(producer):
        clobber = torch.full_like(expected_fields, -123456)
        assert clobber.numel() == expected_fields.numel()
    done_life.synchronize()
    torch.cuda.synchronize()
    assert torch.equal(copied_fields, expected_fields)


def test_pbt_cpu_does_not_retain_cuda_rotamer_caches():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CUDA cache retention test")
    import gc
    import weakref

    from tests.scientific.pack.groups import group_pose
    from tmol.pack.rotamer._build_rotamers import _rotamer_kinforest_device_tables
    from tmol.pack.rotamer._samplers import ConjugatedChiSampler

    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    pose_cuda, ctx = group_pose("lys_biotin_1bdo", cuda_dev)
    pbt_cuda = pose_cuda.packed_block_types
    _annotate_everything(
        ctx.parameter_database.chemical, (FixedAAChiSampler(),), pbt_cuda
    )
    tables = _rotamer_kinforest_device_tables(pbt_cuda, cuda_dev)
    table_ref = weakref.ref(tables[0])

    sampler = ConjugatedChiSampler()
    group, _, _ = sampler.group_conformers(pose_cuda)[0]
    bt_tuple = tuple(pose_cuda.block_type_ind[group.pose, list(group.blocks)].tolist())
    rot_kf, _ = sampler._group_kinforest(pose_cuda, group, block_type_tuple=bt_tuple)
    kf, id_plus1 = ConjugatedChiSampler._group_device_kinforest(
        pbt_cuda, (bt_tuple, group.links), rot_kf, cuda_dev
    )
    kf_id_ref = weakref.ref(kf.id)
    id_plus1_ref = weakref.ref(id_plus1)

    pbt_cpu = pbt_cuda.cpu()
    assert not hasattr(pbt_cpu, "_rotamer_kinforest_device_tables")
    assert not hasattr(pbt_cpu, "_conjugated_device_kinforest_cache")

    del pose_cuda, pbt_cuda, tables, kf, id_plus1, rot_kf, group, ctx
    gc.collect()

    assert table_ref() is None
    assert kf_id_ref() is None
    assert id_plus1_ref() is None
    assert pbt_cpu.device.type == "cpu"


def test_build_rotamers_inference_mode_then_grad_on_linked_pose(torch_device):
    import attr
    from tests.scientific.pack.groups import linked_pose
    from tmol.pack import build_rotamers
    from tmol.pack.rotamer._build_rotamers import _rotamer_kinforest_device_tables
    from tmol.pack.rotamer._samplers import (
        ConjugatedChiSampler,
        IncludeCurrentSampler,
        _add_conjugated_group_sampler,
    )

    pose, ctx = linked_pose("external", torch_device)
    chem_db = ctx.parameter_database.chemical
    task = PackerTask(pose, PackerPalette())
    task.add_conformer_sampler(IncludeCurrentSampler())
    sampler = _add_conjugated_group_sampler(task, pose, sampler=ConjugatedChiSampler())
    task.restrict_to_repacking()
    set_task = SetPackerTask.from_packer_task(task)

    with torch.inference_mode():
        _, rot_inf = build_rotamers(pose, set_task, chem_db)

    pbt = pose.packed_block_types
    tables = _rotamer_kinforest_device_tables(pbt, torch_device)
    assert all(not t.is_inference() for t in tables[:4])
    group, _, _ = sampler.group_conformers(pose)[0]
    bt_tuple = tuple(pose.block_type_ind[group.pose, list(group.blocks)].tolist())
    rot_kf, _ = sampler._group_kinforest(pose, group, block_type_tuple=bt_tuple)
    kf, id_plus1 = ConjugatedChiSampler._group_device_kinforest(
        pbt, (bt_tuple, group.links), rot_kf, torch_device
    )
    assert not kf.id.is_inference()
    assert not id_plus1.is_inference()

    pose_grad = attr.evolve(
        pose, coords=pose.coords.detach().clone().requires_grad_(True)
    )
    _, rot_grad = build_rotamers(pose_grad, set_task, chem_db)
    assert torch.isfinite(rot_grad.coords).all()
    torch.testing.assert_close(
        rot_grad.coords.detach(), rot_inf.coords, rtol=1e-5, atol=1e-5
    )


def test_empty_na_samples_cpu_pose_with_pbt_cpu_after_cuda_warmup(
    default_database, ubq_pdb
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CUDA-warmup to pbt.cpu() NA device test")
    import attr
    from tmol.pack.rotamer._samplers import NaChiRotamerSampler

    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    cpu_dev = torch.device("cpu")

    pose_cuda = pdb_fragment(tmol, ubq_pdb, cuda_dev, 6)
    pbt_cuda = PackedBlockTypes.from_restype_list(
        pose_cuda.packed_block_types.chem_db,
        pose_cuda.packed_block_types.restype_set,
        pose_cuda.packed_block_types.active_block_types,
        device=cuda_dev,
    )
    na_cuda = NaChiRotamerSampler.from_database(default_database, device=cuda_dev)
    cuda_cache = na_cuda.annotate_packed_block_types(pbt_cuda)
    assert cuda_cache["chi_atom"].device.type == "cuda"

    pbt_cpu = pbt_cuda.cpu()
    assert pbt_cpu.na_chi_sampler_cache["chi_atom"].device.type == "cuda"
    pose_cpu = attr.evolve(pose_cuda.to(cpu_dev), packed_block_types=pbt_cpu)
    na_cpu = NaChiRotamerSampler.from_database(default_database, device=cpu_dev)
    task_cpu = PackerTask(pose_cpu, PackerPalette())
    task_cpu.restrict_to_repacking()
    task_cpu.add_conformer_sampler(na_cpu)
    outputs = na_cpu.sample_chi_for_poses(
        pose_cpu, SetPackerTask.from_packer_task(task_cpu)
    )
    assert len(outputs) == 4
    assert all(t.device.type == "cpu" for t in outputs)
    assert pbt_cpu.na_chi_sampler_cache["chi_atom"].device.type == "cpu"

    # Even if a stale CUDA cache dict is passed directly to _empty_na_samples,
    # every returned tensor must live on the requested CPU device.
    from tmol_core.runtime import backend_for_array

    be = backend_for_array(pose_cpu.coords)
    direct = na_cpu._empty_na_samples(be, cpu_dev, cuda_cache, (3,))
    assert all(t.device.type == "cpu" for t in direct)


def test_conjugated_group_coords_returns_detached_dofs(torch_device):
    import attr
    from tests.scientific.pack.groups import group_pose
    from tmol.pack.rotamer._samplers import ConjugatedChiSampler

    pose, _ = group_pose("lys_biotin_1bdo", torch_device)
    pose_grad = attr.evolve(
        pose, coords=pose.coords.detach().clone().requires_grad_(True)
    )
    sampler = ConjugatedChiSampler()
    group, columns, conformers = sampler.group_conformers(pose_grad)[0]
    assert columns
    _, stacked, _ = sampler.group_coords(pose_grad, group, columns, conformers)
    assert not stacked.requires_grad
    assert stacked.grad_fn is None


def test_conjugated_sampler_subclass_group_coords_override_called(torch_device):
    from tests.scientific.pack.groups import group_pose, group_task
    from tmol.pack import build_rotamers
    from tmol.pack.rotamer._samplers import ConjugatedChiSampler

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
    torch.testing.assert_close(rot_spy.coords, rot_base.coords, rtol=1e-5, atol=1e-5)


def test_build_rotamers_differentiable_through_mainchain_and_chi_dofs(
    ubq_pdb, default_database, torch_device, dun_sampler
):
    """Differentiable current-only rotamers and _CopyMainchainDofs propagate gradients."""
    import attr
    from tmol.pack import build_rotamers
    from tmol.pack.rotamer._build_rotamers import copy_mainchain_dofs

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 5)
    coords = pose.coords.detach().clone().requires_grad_(True)
    pose_grad = attr.evolve(pose, coords=coords)

    # Current-only conformers propagate coordinate gradients cleanly.
    task_cur = PackerTask(pose_grad, PackerPalette())
    task_cur.restrict_to_repacking()
    task_cur.add_conformer_sampler(FixedAAChiSampler())
    _, rot_cur = build_rotamers(
        pose_grad, SetPackerTask.from_packer_task(task_cur), default_database.chemical
    )
    (grad,) = torch.autograd.grad((rot_cur.coords**2).sum(), coords)
    assert grad.shape == coords.shape and torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0

    # Chi-sampled conformers with differentiable coords fail loudly.
    task_chi = PackerTask(pose_grad, PackerPalette())
    task_chi.restrict_to_repacking()
    task_chi.add_conformer_sampler(dun_sampler)
    with pytest.raises(NotImplementedError, match="inverse-kinematics"):
        build_rotamers(
            pose_grad,
            SetPackerTask.from_packer_task(task_chi),
            default_database.chemical,
        )

    # Exercise _CopyMainchainDofs forward+backward directly on source and target DOFs.
    from tmol.pack.rotamer._build_rotamers import mainchain_copy_metadata

    pbt = pose.packed_block_types
    _annotate_everything(default_database.chemical, (dun_sampler,), pbt)
    set_task_chi = SetPackerTask.from_packer_task(task_chi)
    _, orig_dofs = _measure_pose_dofs(pose)
    src = orig_dofs.detach().clone().requires_grad_(True)
    n_cons = int(set_task_chi.cons_bt_pose.shape[0])
    conf_inds = torch.arange(n_cons, dtype=torch.int64, device=torch_device)
    bt_for_rot = set_task_chi.cons_bt_block_type.to(torch.int64)
    offsets = exclusive_cumsum(pbt.n_atoms[bt_for_rot].to(torch.int64))
    dst_base = torch.zeros(
        (int(offsets[-1]) + int(pbt.n_atoms[bt_for_rot[-1]]) + 1, 9),
        dtype=src.dtype,
        device=torch_device,
        requires_grad=True,
    )
    dst_mut = dst_base.clone()
    metadata, sampler_idx = mainchain_copy_metadata(
        pose,
        set_task_chi,
        dun_sampler.sampler_name(),
        conf_inds,
        bt_for_rot,
        conf_inds,
        offsets,
    )
    copy_mainchain_dofs(*metadata, src, dst_mut, sampler_idx)
    g_src, g_dst = torch.autograd.grad((dst_mut * 2.0).sum(), (src, dst_base))
    assert torch.isfinite(g_src).all() and torch.isfinite(g_dst).all()
    assert float(g_src.abs().sum()) > 0.0


def test_rotamer_kinforest_device_cache_invalidates_on_frame_change(
    ubq_pdb, default_database, torch_device
):
    import attr
    from tmol.pack import build_rotamers, create_dunbrack_sampler_from_database

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch_device
    )
    task = PackerTask(pose)
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    set_task = SetPackerTask.from_packer_task(task)
    pbt = pose.packed_block_types

    orig = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()
    rk = pbt.rotamer_kinforest
    bid = int(pose.block_type_ind[0, 0])
    fx, fz = rk.frame_x.copy(), rk.frame_z.copy()
    fx[bid, 0], fz[bid, 0] = fz[bid, 0], fx[bid, 0]
    changed = attr.evolve(rk, frame_x=fx, frame_z=fz)
    pbt.rotamer_kinforest = changed

    warm = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()
    pbt.rotamer_kinforest = attr.evolve(changed, id=changed.id.copy())
    cold = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()

    assert float((orig - warm).abs().max()) > 1.0
    assert torch.equal(warm, cold)


def test_rotamer_kinforest_cpu_observes_inplace_frame_mutation(
    ubq_pdb, default_database
):
    import attr
    from tmol.pack import build_rotamers, create_dunbrack_sampler_from_database

    cpu = torch.device("cpu")
    pose = pdb_fragment(tmol, ubq_pdb, cpu, 4)
    sampler = create_dunbrack_sampler_from_database(default_database, device=cpu)
    task = PackerTask(pose)
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    set_task = SetPackerTask.from_packer_task(task)
    pbt = pose.packed_block_types

    orig = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()
    rk = pbt.rotamer_kinforest
    bid = int(pose.block_type_ind[0, 0])
    rk.frame_x[bid, 0], rk.frame_z[bid, 0] = rk.frame_z[bid, 0], rk.frame_x[bid, 0]
    warm = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()
    pbt.rotamer_kinforest = attr.evolve(rk, id=rk.id.copy())
    cold = build_rotamers(pose, set_task, default_database.chemical)[1].coords.clone()

    assert float((orig - warm).abs().max()) > 1.0
    assert torch.equal(warm, cold)


def test_pack_import_does_not_require_native_extension():
    import subprocess
    import sys

    code = (
        "import importlib.abc, sys\n"
        "class _NoNative(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'tmol._C':\n"
        "            raise ModuleNotFoundError(fullname, name=fullname)\n"
        "sys.meta_path.insert(0, _NoNative())\n"
        "import tmol.pack\n"
        "from tmol.pack import FixedAAChiSampler\n"
        "assert isinstance(FixedAAChiSampler(), FixedAAChiSampler)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_compact_conformer_forest_sync_free_and_zero_atom_safe(
    ubq_pdb, default_database, torch_device
):
    from tmol.pack import build_rotamers, create_dunbrack_sampler_from_database
    from tmol.pack.rotamer._build_rotamers import _compact_conformer_forest_device

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch_device
    )
    task = PackerTask(pose)
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )

    pbt = pose.packed_block_types
    bt = pose.block_type_ind.flatten().long()
    n_atoms = pbt.n_atoms[bt].long()
    starts = n_atoms.cumsum(0) - n_atoms
    total = int(n_atoms.sum())

    n_zero = n_atoms.clone()
    n_zero[1] = 0
    n_zero[-1] = 0
    starts_zero = n_zero.cumsum(0) - n_zero
    total_zero = int(n_zero.sum())

    # Warm device tables before checking sync-free compaction on CUDA.
    _compact_conformer_forest_device(
        pbt, bt, n_atoms, starts, starts, total, torch_device
    )
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        compact = _compact_conformer_forest_device(
            pbt, bt, n_atoms, starts, starts, total, torch_device
        )
        compact_zero = _compact_conformer_forest_device(
            pbt, bt, n_zero, starts_zero, starts_zero, total_zero, torch_device
        )
    finally:
        if torch_device.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")

    assert int(compact[2, 0]) == 0
    assert torch.all(compact[2, starts + 1] == 0)
    assert int(compact_zero[2, 0]) == 0
    assert int(compact_zero[2, int(starts_zero[0]) + 1]) == 0
    assert int(compact_zero[2, int(starts_zero[2]) + 1]) == 0


def test_dunbrack_subclass_none_annotation_hooks(
    ubq_pdb, default_database, torch_device
):
    from tmol.pack import DunbrackChiSampler, create_dunbrack_sampler_from_database

    pose = pdb_fragment(tmol, ubq_pdb, torch_device, 4)
    base = create_dunbrack_sampler_from_database(default_database, device=torch_device)
    pbt = PackedBlockTypes.from_restype_list(
        pose.packed_block_types.chem_db,
        pose.packed_block_types.restype_set,
        pose.packed_block_types.active_block_types,
        device=torch_device,
    )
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
    assert len(seen_pbt) >= 2
    assert defined.shape == bt_inds.shape
