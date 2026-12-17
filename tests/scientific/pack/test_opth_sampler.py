import attr
import numpy as np
import pytest

from tests.data import data_path
from tmol_core.io import atom_array_from_file
from tmol_core.pack.task import SetPackerTask
from tmol_core.runtime import backend_for_pose, to_numpy
from . import check_bump_filtered_pack, get_packer_sfxn, setup_pose_stack_and_task


@pytest.mark.parametrize("kind", ["na", "opth"])
def test_changing_budget_rebuilds_both_annotation_levels(
    kind, api, backend, default_database, pbt
):
    sampler = (
        backend.na_sampler(default_database) if kind == "na" else api.pack.OptHSampler()
    )

    def annotate(current):
        if kind == "na":
            cache = current.annotate_packed_block_types(pbt)
            assert current.annotate_packed_block_types(pbt) is cache
            return cache["n_combos"]
        current._annotate_packed_block_types(pbt)
        cache = pbt.opth_sample_cache
        current._annotate_packed_block_types(pbt)
        assert pbt.opth_sample_cache is cache
        return cache.n_proton_samples

    counts = []
    for limit in (100000, 1, 100000):
        current = attr.evolve(
            sampler, chi_sample_expanded_limit=limit, chi_sample_limit=limit
        )
        counts.append(to_numpy(annotate(current)).copy())
    assert np.any(counts[0] > counts[1])
    np.testing.assert_array_equal(counts[0], counts[2], strict=True)


def test_changing_flip_setting_updates_buildable_types(api, backend, pbt):
    indices = backend.array(
        [i for i, bt in enumerate(pbt.active_block_types) if bt.name == "ASN"],
        np.int32,
    )
    assert len(indices) == 1
    for flip in (False, True, False, True):
        sampler = api.pack.OptHSampler(flip_NHQ=flip)
        assert bool(sampler.defines_rotamers_for_block_types(pbt, indices)[0]) == flip


@pytest.fixture
def opth_task(api, device, ubiquitin):
    def prepare(*, flip_nhq=True):
        pose, task = setup_pose_stack_and_task(
            [ubiquitin(76)] * 4, device, api.pack.OptHSampler(flip_NHQ=flip_nhq)
        )
        for sampler in task.conformer_samplers:
            assert id(sampler) in task.conformer_sampler_index
        return pose, task

    return prepare


def test_pack_rotamers_optH(backend, device, default_database, opth_task):
    pose, task = opth_task()
    score = get_packer_sfxn(default_database, device)
    check_bump_filtered_pack(backend, pose, score, task)


def test_optH_rotamer_sampler_flipNHQ(api, opth_task):
    _check_proton_chis(api, *opth_task())


def test_optH_rotamer_sampler_no_flipNHQ(api, opth_task):
    _check_proton_chis(api, *opth_task(flip_nhq=False))


def _check_proton_chis(api, pose, task):
    """Check all allowed rotamers with one batch of dihedrals per coordinate array."""
    task = SetPackerTask.from_packer_task(task)
    pose, rotamers = api.pack.build_rotamers(
        pose, task, pose.packed_block_types.chem_db
    )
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


def test_optH_flips_a_doubly_protonated_histidine_ring_back(api, device):
    # 1YG0 ASN13-HIS14-CYS15; His14 is deposited with HD1 and HE2 (HIS_POS).
    array = atom_array_from_file(
        data_path("atomworks_regressions/his_pos_ring_1yg0.cif.zst")
    )
    his = array.res_id == 14
    ring_names = ["ND1", "CD2", "CE1", "NE2", "HD1", "HD2", "HE1", "HE2"]
    ring = his & np.isin(array.atom_name, ring_names)
    cb, cg = (array.coord[his & (array.atom_name == n)][0] for n in ("CB", "CG"))
    axis = (cg - cb) / np.linalg.norm(cg - cb)
    arm = array.coord[ring] - cg
    flipped = array.copy()
    flipped.coord[ring] = cg + 2 * np.outer(arm @ axis, axis) - arm
    rings = []
    for structure in (array, flipped):
        pose = api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=True
        )
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        assert bt.name == "HIS_POS"
        start = int(pose.block_coord_offset[0, 1])
        rings.append(
            to_numpy(pose.coords)[
                0, [start + bt.atom_to_idx[n] for n in ("ND1", "NE2")]
            ]
        )
    np.testing.assert_allclose(*rings, atol=0.1, rtol=0, strict=True, equal_nan=False)
