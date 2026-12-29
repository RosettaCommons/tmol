import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest
import torch
from torch.testing import assert_close

import tmol.pack.rotamer.dunbrack._compiled  # noqa F401
from tmol import PackerPalette, PackerTask, PoseStackBuilder
from tmol.pack import (
    DunbrackChiSampler,
    SetPackerTask,
    create_dunbrack_sampler_from_database,
)
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.tests.data import no_termini_pose_stack_from_pdb
from tmol_core.array import exclusive_cumsum
from tests.scientific.score.dunbrack import table_indices
from . import get_compiled

# PHE from the Dunbrack table at phi=-110 and psi=140, in probability order.
_PHE_PROBABILITIES = np.fromstring(
    "0.18027 0.165068 0.116819 0.109428 0.0965739 0.0861078 "
    "0.0823506 0.0801794 0.0376458 0.0259214 0.00589813 0.00565283 "
    "0.00435724 0.00288873 0.000622143 9.6065e-05 9.55346e-05 2.59811e-05",
    sep=" ",
)


def _ti32(values, device):
    return torch.tensor(values, dtype=torch.int32, device=device)


def _zi32(shape, device):
    return torch.zeros(shape, dtype=torch.int32, device=device)


def _bb_params(params):
    return (
        params.rotameric_bb_start,
        params.rotameric_bb_step,
        params.rotameric_bb_periodicity,
        params.rotameric_bb_source_start,
        params.rotameric_bb_is_mirrored,
    )


def _assert_i32(expected, actual):
    assert_equal(np.array(expected, dtype=np.int32), actual.cpu())


def _resolver_and_db(default_database, device):
    resolver = DunbrackParamResolver.from_database(default_database.scoring.dun, device)
    return resolver, resolver.sampling_db


def _six_residue_tables(resolver, device):
    lys, ser, leu, trp, cys, tyr = table_indices(
        resolver, ("LYS", "SER", "LEU", "TRP", "CYS", "TYR"), device
    )
    return _ti32([[0, lys], [0, ser], [1, leu], [1, trp], [1, cys], [2, tyr]], device)


def _repack_task(pose_stack, sampler):
    task = PackerTask(pose_stack, PackerPalette())
    task.add_conformer_sampler(sampler)
    task.restrict_to_repacking()
    return SetPackerTask.from_packer_task(task)


def test_sampler_resolves_unindexed_cuda(default_database, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("Requires CUDA")

    sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch.device("cuda")
    )
    concrete_sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch_device
    )
    keyword_resolver = DunbrackParamResolver.from_database(
        dun_database=default_database.scoring.dun, device=torch.device("cuda")
    )
    assert sampler.device == torch_device
    assert sampler.dun_param_resolver is concrete_sampler.dun_param_resolver
    assert sampler.dun_param_resolver is keyword_resolver


def test_determine_n_possible_rots(default_database, torch_device):
    resolver, dun_params = _resolver_and_db(default_database, torch_device)
    rottable_set_for_brt = _six_residue_tables(resolver, torch_device)
    n_possible_rotamers_per_brt = _zi32((6,), torch_device)

    get_compiled().determine_n_possible_rots(
        rottable_set_for_brt,
        dun_params.n_rotamers_for_tableset,
        n_possible_rotamers_per_brt,
    )

    n_poss_gold = dun_params.n_rotamers_for_tableset[
        rottable_set_for_brt[:, 1].to(torch.int64)
    ].to(torch.int32)
    assert_equal(n_poss_gold.cpu().numpy(), n_possible_rotamers_per_brt.cpu().numpy())


def test_fill_in_brt_for_possrots(torch_device):
    offsets = _ti32(np.array([0, 5, 10, 15], dtype=np.int32), torch_device)
    brt_for_possrot = _zi32((20,), torch_device)
    get_compiled().fill_in_brt_for_possrots(offsets, brt_for_possrot)
    _assert_i32([0] * 5 + [1] * 5 + [2] * 5 + [3] * 5, brt_for_possrot)


def test_interpolate_probabilities_for_possible_rotamers(
    default_database, torch_device
):
    compiled = get_compiled()
    resolver, params = _resolver_and_db(default_database, torch_device)
    (phe,) = table_indices(resolver, ("PHE",), torch_device)
    table = _ti32([[0, phe]], torch_device)
    owners = _zi32(len(_PHE_PROBABILITIES), torch_device)
    offsets = _zi32(1, torch_device)

    def interpolate(dihedrals):
        probabilities = torch.full_like(owners, -1.0, dtype=torch.float32)
        compiled.interpolate_probabilities_for_possible_rotamers(
            params.rotameric_prob_tables,
            params.rotprob_table_sizes,
            params.rotprob_table_strides,
            *_bb_params(params),
            params.n_rotamers_for_tableset_offsets,
            params.sorted_rotamer_2_rotamer,
            table,
            owners,
            offsets,
            dihedrals,
            probabilities,
        )
        return probabilities

    angles = torch.tensor(
        np.deg2rad([-110, 140]), dtype=torch.float32, device=torch_device
    )
    assert_allclose(
        _PHE_PROBABILITIES, interpolate(angles).cpu().numpy(), rtol=1e-5, atol=1e-5
    )
    # The upper endpoint must wrap to bin zero.
    start = params.rotameric_bb_start[phe]
    assert_close(
        interpolate(start + params.rotameric_bb_periodicity[phe]), interpolate(start)
    )


@pytest.mark.parametrize(
    "limits, expected",
    [([0.95], [9]), ([0.95, 0.99], [9, 12])],
    ids=["single", "two"],
)
def test_determine_n_base_rotamers_to_build(torch_device, limits, expected):
    n_rows, width = len(limits), len(_PHE_PROBABILITIES)
    rows = torch.arange(n_rows, dtype=torch.int32, device=torch_device)
    counts = torch.zeros_like(rows)
    probs = torch.tensor(_PHE_PROBABILITIES, dtype=torch.float32, device=torch_device)
    get_compiled().determine_n_base_rotamers_to_build(
        torch.tensor(limits, device=torch_device),
        torch.full_like(rows, width),
        rows.repeat_interleave(width),
        rows * width,
        probs.repeat(n_rows),
        counts,
    )
    assert counts.tolist() == expected


def test_count_expanded_rotamers(default_database, torch_device):
    resolver, dun_params = _resolver_and_db(default_database, torch_device)
    chi_expansion = _ti32(
        [
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
        ],
        torch_device,
    )
    non_dunbrack_counts = _zi32((6, 4), torch_device)
    for row, col, count in ((1, 1, 18), (4, 1, 3), (5, 2, 2)):
        non_dunbrack_counts[row, col] = count
    n_expansions = _zi32((6,), torch_device)
    expansion_prods = _zi32((6, 4), torch_device)
    n_rotamers = _ti32([2] * 6, torch_device)
    n_rotamers_offsets = _zi32((6,), torch_device)

    nrots = get_compiled().count_expanded_rotamers(
        _ti32([4, 2, 2, 2, 2, 3], torch_device),
        _six_residue_tables(resolver, torch_device),
        dun_params.nchi_for_table_set,
        chi_expansion,
        non_dunbrack_counts,
        n_expansions,
        expansion_prods,
        n_rotamers,
        n_rotamers_offsets,
    )
    assert nrots == 200
    _assert_i32([9, 54, 1, 9, 9, 18], n_expansions)
    _assert_i32(
        [
            [3, 1, 1, 1],
            [18, 1, 0, 0],
            [1, 1, 0, 0],
            [3, 1, 0, 0],
            [3, 1, 0, 0],
            [6, 2, 1, 0],
        ],
        expansion_prods,
    )
    _assert_i32([18, 108, 2, 18, 18, 36], n_rotamers)
    _assert_i32([0, 18, 126, 128, 146, 164], n_rotamers_offsets)


@pytest.mark.parametrize(
    "widths", [[18, 108, 2, 18, 18, 36], [0, 18, 0, 515, 1, 0], [0, 0], []]
)
def test_map_from_rotamer_index_to_brt(torch_device, widths):
    sizes = _ti32(widths, torch_device)
    offsets = sizes.cumsum(0, dtype=torch.int32) - sizes
    owners = sizes.new_full((sum(widths),), -1)
    get_compiled().map_from_rotamer_index_to_brt(offsets, owners)
    assert owners.tolist() == [
        idx for idx, count in enumerate(widths) for _ in range(count)
    ]


def test_cutoff_counts_every_eligible_prefix(torch_device):
    # Exclusive prefixes equal to the limit count, even after an earlier
    # prefix exceeded it. The middle segment is empty.
    widths = _ti32([4, 0, 2], torch_device)
    rows = torch.arange(3, dtype=torch.int32, device=torch_device)
    counts = torch.full_like(rows, -1)
    get_compiled().determine_n_base_rotamers_to_build(
        torch.full((3,), 0.5, device=torch_device),
        widths,
        rows.repeat_interleave(widths),
        widths.cumsum(0, dtype=torch.int32) - widths,
        torch.tensor([0.75, -0.25, 0, 0.5, 0.5, 0.25], device=torch_device),
        counts,
    )
    assert counts.tolist() == [3, 0, 2]


def test_sample_chi_for_rotamers(default_database, torch_device):
    resolver, dun_params = _resolver_and_db(default_database, torch_device)
    # Sample PHE at a grid point with one extra non-Dunbrack chi.
    (phe,) = table_indices(resolver, ("PHE",), torch_device)
    non_dunbrack_expansion = torch.tensor(
        np.array([[[np.nan, np.nan], [np.nan, np.nan], [0.25, 1.25]]]),
        dtype=torch.float32,
        device=torch_device,
    )
    backbone_dihedrals = torch.tensor(
        np.pi / 180 * np.array([-110, 140]), dtype=torch.float32, device=torch_device
    )
    chi_for_rotamers = torch.zeros(
        (18 * 9, 3), dtype=torch.float32, device=torch_device
    )

    get_compiled().sample_chi_for_rotamers(
        dun_params.rotameric_mean_tables,
        dun_params.rotameric_sdev_tables,
        dun_params.rotmean_table_sizes,
        dun_params.rotmean_table_strides,
        dun_params.rotameric_meansdev_tableset_offsets,
        *_bb_params(dun_params),
        dun_params.sorted_rotamer_2_rotamer,
        dun_params.nchi_for_table_set,
        _ti32([[0, phe]], torch_device),
        _ti32([[1, 1, 0, 0]], torch_device),
        non_dunbrack_expansion,
        _ti32([3], torch_device),
        backbone_dihedrals,
        _ti32([0], torch_device),
        _zi32((18 * 9,), torch_device),
        _ti32([18], torch_device),
        dun_params.n_rotamers_for_tableset_offsets,
        _ti32([[6, 2, 1]], torch_device),
        chi_for_rotamers,
    )

    chi1_means = np.array(
        [-66.8, 178.4, -66.8, -66.8, -66.8, -66.8, -66.8, 178.4, 178.4]
    )
    chi2_means = np.array([93, 78.2, 119.6, -26.6, 2.1, 35.2, 71, 101, 54.5])
    chi1_sdevs = np.array([8.4, 10.5, 8.4, 8.4, 8.4, 8.4, 8.4, 10.5, 10.5])
    chi2_sdevs = np.array([8.1, 8, 8.1, 8.7, 8.4, 9.3, 6.8, 6.7, 7])
    chi_for_rotamers_gold = np.zeros((18 * 9, 3), dtype=np.float32)
    ar162 = np.arange(162, dtype=int)
    rot_idx = ar162 // 18
    for col, means, sdevs, mod, lo, hi in (
        (0, chi1_means, chi1_sdevs, 18, 6, 12),
        (1, chi2_means, chi2_sdevs, 6, 2, 4),
    ):
        chi_for_rotamers_gold[:, col] = means[rot_idx]
        minus, plus = ar162 % mod < lo, ar162 % mod >= hi
        chi_for_rotamers_gold[minus, col] -= sdevs[rot_idx][minus]
        chi_for_rotamers_gold[plus, col] += sdevs[rot_idx][plus]
    chi_for_rotamers_gold *= np.pi / 180
    chi_for_rotamers_gold[ar162 % 2 == 0, 2] = 0.25
    chi_for_rotamers_gold[ar162 % 2 == 1, 2] = 1.25

    assert_allclose(chi_for_rotamers_gold, chi_for_rotamers.cpu(), atol=1e-5, rtol=1e-5)


def test_package_samples_for_output(default_database, ubq_pdb, torch_device):
    sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch_device
    )
    dev = sampler.device
    pose_stack = PoseStackBuilder.from_poses(
        [
            no_termini_pose_stack_from_pdb(
                ubq_pdb, torch_device, residue_start=start, residue_end=end
            )
            for start, end in ((5, 11), (1, 8))
        ],
        device=torch_device,
    )
    pbt = pose_stack.packed_block_types
    task = _repack_task(pose_stack, sampler)
    for rt in pbt.active_block_types:
        sampler.annotate_residue_type(rt)
    sampler.annotate_packed_block_types(pbt)

    self_ind = task.conformer_sampler_index[id(sampler)]
    allowed_mask = torch.logical_and(
        task.per_block_conformer_sampler_allowed[
            task.cons_bt_pose, task.cons_bt_block, self_ind
        ],
        task.is_cons_bt_allowed,
    )
    allowed_gbt = torch.nonzero(allowed_mask, as_tuple=True)[0]
    allowed_block = task.global_block_ind_for_considered_block_types[allowed_gbt]
    allowed_bt = task.cons_bt_block_type[allowed_gbt]
    cache = pbt.dun_sampler_cache
    rottables = cache.rottable_set_for_bt[allowed_bt]
    buildable_mask = rottables != -1
    bbt_inds = torch.nonzero(buildable_mask, as_tuple=True)[0]
    bbt_to_gbt, bbt_bt = allowed_gbt[bbt_inds], allowed_bt[bbt_inds]

    uniq_blocks, block_for_bbt = torch.unique(
        allowed_block[bbt_inds], return_inverse=True
    )
    uniq_blocks = uniq_blocks.to(torch.int64)
    bubl_and_rottable = torch.stack((block_for_bbt, rottables[bbt_inds]), dim=1).to(
        dtype=torch.int32, device=dev
    )

    n_blocks = uniq_blocks.shape[0]
    dihedral_atoms = torch.full((2 * n_blocks, 4), -1, dtype=torch.int32, device=dev)
    even = 2 * torch.arange(n_blocks, dtype=torch.int64, device=dev)
    for offset in (0, 1):
        dihedral_atoms[even + offset, :] = sampler.atom_indices_for_backbone_dihedral(
            pose_stack, offset
        ).reshape(-1, 4)[uniq_blocks, :]
    chi_expansion = task.per_block_chi_expansion[
        task.cons_bt_pose, task.cons_bt_block, task.cons_bt_which_block_type
    ][bbt_to_gbt]
    n_chi_for_bbt = (cache.chi_defining_atom[bbt_bt] >= 0).sum(dim=1).to(torch.int32)
    n_bbts = bbt_inds.shape[0]
    n_rotameric_sets = int(
        sampler.dun_param_resolver.rotameric_table_indices["dun_table_name"].max() + 1
    )
    is_semi = bubl_and_rottable[:, 1].to(torch.int64) >= n_rotameric_sets
    prob_cumsum_limit_for_bbt = torch.where(
        is_semi,
        torch.full((n_bbts,), 0.98, dtype=torch.float32, device=dev),
        torch.full((n_bbts,), 0.98, dtype=torch.float32, device=dev),
    )
    # Treat all residues as buried (dim2 index 1).
    sampled_chi = sampler.launch_rotamer_building(
        pose_stack.coords.reshape(-1, 3),
        torch.full((n_blocks,), 2, dtype=torch.int32, device=dev),
        2 * torch.arange(n_blocks, dtype=torch.int32, device=dev),
        dihedral_atoms,
        bubl_and_rottable,
        chi_expansion,
        cache.non_dunbrack_samples[bbt_bt, :, 1],
        cache.non_dunbrack_sample_counts[bbt_bt, :, 1],
        prob_cumsum_limit_for_bbt,
        nchi_for_buildable_restype=n_chi_for_bbt,
    )
    n_rots_for_bbt, n_rots = sampled_chi[0], sampled_chi[3].shape[0]

    results = sampler.package_samples_for_output(
        pbt,
        task,
        task.cons_bt_pose.shape[0],
        bbt_to_gbt,
        bbt_bt,
        cache.max_n_chi,
        sampled_chi,
    )
    (
        n_rots_for_gbt,
        gbt_for_rotamer,
        chi_defining_atom_for_rotamer,
        chi_for_rotamers,
    ) = results

    offsets_for_gbt = exclusive_cumsum(n_rots_for_gbt)

    n_rots_for_gbt_gold = np.zeros(task.cons_bt_block_type.shape[0], dtype=np.int32)
    n_rots_for_gbt_gold[allowed_gbt.cpu().numpy()[buildable_mask.cpu().numpy()]] = (
        n_rots_for_bbt.cpu().numpy()
    )

    rt_for_rot_gold = np.zeros((n_rots + 1,), dtype=np.int32)
    for rotamer in offsets_for_gbt.cpu().numpy():
        rt_for_rot_gold[rotamer] += 1
    rt_for_rot_gold = np.cumsum(rt_for_rot_gold[:-1]) - 1

    assert results[0].device == torch_device
    assert results[1].device == torch_device
    assert results[2].device == torch_device
    assert results[3].device == torch_device
    assert_equal(n_rots_for_gbt_gold, results[0].cpu().numpy())
    assert_equal(rt_for_rot_gold, results[1].cpu().numpy())


def test_sampler_equality_requires_a_sampler(dun_sampler):
    assert dun_sampler == DunbrackChiSampler(dun_sampler.dun_param_resolver)
    assert dun_sampler != None  # noqa: E711
    assert dun_sampler != hash(dun_sampler)


def test_dunbrack_sampler_rejects_device_mismatch_with_value_error(
    ubq_pdb, default_database, torch_device
):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for cross-device mismatch")
    other = (
        torch.device("cpu") if torch_device.type == "cuda" else torch.device("cuda:0")
    )
    pose = no_termini_pose_stack_from_pdb(
        ubq_pdb, torch_device, residue_start=0, residue_end=6
    )
    sampler = create_dunbrack_sampler_from_database(default_database, device=other)
    set_task = _repack_task(pose, sampler)
    with pytest.raises(ValueError, match="device"):
        sampler.sample_chi_for_poses(pose, set_task)
