"""OptH rotamers for the four-pose ubiquitin packing checks."""

import numpy as np

from tests.data import data_path, read_text
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import backend_for_pose, to_numpy


def checked_ubiquitin_rotamers(api, device, *, flip_nhq=True):
    single = api.pose_stack_from_file(
        read_text(data_path("pdb", "1ubq.pdb")),
        device=device,
        residue_start=0,
        residue_end=76,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose = api.PoseStackBuilder.from_poses([single] * 4, device=device)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(api.pack.IncludeCurrentSampler())
    task.add_conformer_sampler(api.pack.OptHSampler(flip_NHQ=flip_nhq))
    task.add_conformer_sampler(api.pack.FixedAAChiSampler())
    for sampler in task.conformer_samplers:
        assert id(sampler) in task.conformer_sampler_index

    task = SetPackerTask.from_packer_task(task)
    pose, rotamers = api.pack.build_rotamers(
        pose, task, pose.packed_block_types.chem_db
    )
    _check_proton_chis(pose, task, rotamers)
    return pose, rotamers


def _check_proton_chis(pose, task, rotamers):
    """Check all allowed rotamers with one batch of dihedrals per coordinate array."""
    types = pose.packed_block_types.active_block_types
    original = to_numpy(task.per_block_orig_block_type)
    offsets = to_numpy(pose.block_coord_offset)
    counts = to_numpy(rotamers.n_rots_for_block)
    starts = to_numpy(rotamers.rot_offset_for_block)
    rot_offsets = to_numpy(rotamers.coord_offset_for_rot)
    source, sampled, labels = [], [], []
    for p, b in zip(
        task.allowed_bt_pose.tolist(), task.allowed_bt_block.tolist(), strict=True
    ):
        bt = types[original[p, b]]
        assert hasattr(bt, "opth_sampler_cache")
        cache = bt.opth_sampler_cache
        count = counts[p, b]
        if cache.nhq_chi_col < 0:
            # One extra sample retains the input conformation.
            assert cache.n_proton_samples == 0 or count == cache.n_proton_samples + 1
            continue
        atoms = cache.nhq_chi_4atoms
        for r in range(count):
            source.append((p, offsets[p, b] + atoms))
            sampled.append(rot_offsets[starts[p, b] + r] + atoms)
            labels.append((p, b, bt.name3, r))

    runtime = backend_for_pose(pose)

    def chi(xyz):
        return to_numpy(runtime.coord_dihedrals(*(xyz[:, i] for i in range(4))))

    assert sampled, "ubiquitin should contain NHQ rotamers"
    poses, atoms = map(np.asarray, zip(*source))
    input_chi = chi(pose.coords[poses[:, None], atoms])
    rot_chi = chi(rotamers.coords[np.asarray(sampled)])
    # Histidine can also change tautomer when NHQ flips are disabled.
    delta = (np.degrees(rot_chi - input_chi) + 180.0) % 360.0 - 180.0
    for label, angle in zip(labels, delta, strict=True):
        assert min(abs(angle), 180 - abs(angle)) < 1.0, (label, angle)
