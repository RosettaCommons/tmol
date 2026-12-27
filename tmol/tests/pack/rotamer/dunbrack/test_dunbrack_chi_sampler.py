import numpy
import pytest
import torch

import tmol.pack.rotamer.dunbrack._compiled  # noqa F401
from tmol import (
    PackerPalette,
    PackerTask,
    PoseStackBuilder,
)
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
        dun_database=default_database.scoring.dun,
        device=torch.device("cuda"),
    )

    assert sampler.device == torch_device
    assert sampler.dun_param_resolver is concrete_sampler.dun_param_resolver
    assert sampler.dun_param_resolver is keyword_resolver


def test_determine_n_possible_rots(default_database, torch_device):
    compiled = get_compiled()
    resolver = DunbrackParamResolver.from_database(
        default_database.scoring.dun, torch_device
    )
    dun_params = resolver.sampling_db

    lys, ser, leu, trp, cys, tyr = table_indices(
        resolver, ("LYS", "SER", "LEU", "TRP", "CYS", "TYR"), torch_device
    )
    rottable_set_for_buildable_restype = torch.tensor(
        [[0, lys], [0, ser], [1, leu], [1, trp], [1, cys], [2, tyr]],
        dtype=torch.int32,
        device=torch_device,
    )

    n_possible_rotamers_per_brt = torch.zeros(
        (6,), dtype=torch.int32, device=torch_device
    )

    compiled.determine_n_possible_rots(
        rottable_set_for_buildable_restype,
        dun_params.n_rotamers_for_tableset,
        n_possible_rotamers_per_brt,
    )

    n_poss_gold = dun_params.n_rotamers_for_tableset[
        rottable_set_for_buildable_restype[:, 1].to(torch.int64)
    ].to(torch.int32)
    numpy.testing.assert_equal(
        n_poss_gold.cpu().numpy(), n_possible_rotamers_per_brt.cpu().numpy()
    )


def test_fill_in_brt_for_possrots(torch_device):
    compiled = get_compiled()

    def _ti32(the_list):
        return torch.tensor(the_list, dtype=torch.int32, device=torch_device)

    offsets = numpy.array([0, 5, 10, 15], dtype=numpy.int32)
    possible_rotamer_offset_for_brt = _ti32(offsets)
    brt_for_possrot = torch.zeros((20,), dtype=torch.int32, device=torch_device)
    compiled.fill_in_brt_for_possrots(possible_rotamer_offset_for_brt, brt_for_possrot)

    brt_for_possrot_gold = numpy.array(
        [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5, dtype=numpy.int32
    )
    numpy.testing.assert_equal(brt_for_possrot_gold, brt_for_possrot.cpu())


# PHE from the Dunbrack table at phi=-110 and psi=140, in probability order.
_PHE_PROBABILITIES = numpy.array(
    [
        0.18027,
        0.165068,
        0.116819,
        0.109428,
        0.0965739,
        0.0861078,
        0.0823506,
        0.0801794,
        0.0376458,
        0.0259214,
        0.00589813,
        0.00565283,
        0.00435724,
        0.00288873,
        0.000622143,
        9.6065e-05,
        9.55346e-05,
        2.59811e-05,
    ]
)


def test_interpolate_probabilities_for_possible_rotamers(
    default_database, torch_device
):
    compiled = get_compiled()
    resolver = DunbrackParamResolver.from_database(
        default_database.scoring.dun, torch_device
    )
    params = resolver.sampling_db
    (phe,) = table_indices(resolver, ("PHE",), torch_device)
    table = torch.tensor([[0, phe]], dtype=torch.int32, device=torch_device)
    owners = torch.zeros(
        len(_PHE_PROBABILITIES), dtype=torch.int32, device=torch_device
    )
    offsets = torch.zeros(1, dtype=torch.int32, device=torch_device)

    def interpolate(dihedrals):
        probabilities = torch.full_like(owners, -1.0, dtype=torch.float32)
        compiled.interpolate_probabilities_for_possible_rotamers(
            params.rotameric_prob_tables,
            params.rotprob_table_sizes,
            params.rotprob_table_strides,
            params.rotameric_bb_start,
            params.rotameric_bb_step,
            params.rotameric_bb_periodicity,
            params.rotameric_bb_source_start,
            params.rotameric_bb_is_mirrored,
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
        numpy.deg2rad([-110, 140]), dtype=torch.float32, device=torch_device
    )
    numpy.testing.assert_allclose(
        _PHE_PROBABILITIES, interpolate(angles).cpu().numpy(), rtol=1e-5, atol=1e-5
    )
    # The upper endpoint must wrap to bin zero.
    start = params.rotameric_bb_start[phe]
    torch.testing.assert_close(
        interpolate(start + params.rotameric_bb_periodicity[phe]), interpolate(start)
    )


@pytest.mark.parametrize(
    "limits, expected",
    [([0.95], [9]), ([0.95, 0.99], [9, 12])],
    ids=["single", "two"],
)
def test_determine_n_base_rotamers_to_build(torch_device, limits, expected):
    n = len(limits)
    width = len(_PHE_PROBABILITIES)
    rows = torch.arange(n, dtype=torch.int32, device=torch_device)
    counts = torch.zeros_like(rows)
    get_compiled().determine_n_base_rotamers_to_build(
        torch.tensor(limits, device=torch_device),
        torch.full_like(rows, width),
        rows.repeat_interleave(width),
        rows * width,
        torch.tensor(
            _PHE_PROBABILITIES, dtype=torch.float32, device=torch_device
        ).repeat(n),
        counts,
    )
    assert counts.tolist() == expected


def test_count_expanded_rotamers(default_database, torch_device):
    compiled = get_compiled()
    resolver = DunbrackParamResolver.from_database(
        default_database.scoring.dun, torch_device
    )
    dun_params = resolver.sampling_db

    def _ti32(the_list):
        return torch.tensor(the_list, dtype=torch.int32, device=torch_device)

    nchi_for_buildable_restype = _ti32([4, 2, 2, 2, 2, 3])
    lys, ser, leu, trp, cys, tyr = table_indices(
        resolver, ("LYS", "SER", "LEU", "TRP", "CYS", "TYR"), torch_device
    )
    rottable_set_for_buildable_restype = _ti32(
        [[0, lys], [0, ser], [1, leu], [1, trp], [1, cys], [2, tyr]]
    )
    chi_expansion_for_buildable_restype = _ti32(
        [
            [1, 1, 0, 0],  # 9      9
            [1, 0, 0, 0],  # 3*18  54
            [0, 0, 0, 0],  # 1      1
            [1, 1, 0, 0],  # 9      9
            [1, 0, 0, 0],  # 1*3    9
            [1, 1, 0, 0],  # 9*2   18
        ]
    )
    non_dunbrack_expansion_counts_for_buildable_restype = _ti32(numpy.zeros((6, 4)))
    non_dunbrack_expansion_counts_for_buildable_restype[1, 1] = 18
    non_dunbrack_expansion_counts_for_buildable_restype[4, 1] = 3
    non_dunbrack_expansion_counts_for_buildable_restype[5, 2] = 2
    n_expansions_for_brt = _ti32([0] * 6)
    expansion_dim_prods_for_brt = _ti32([0] * 24).reshape((6, 4))
    n_rotamers_to_build_per_brt = _ti32([2] * 6)
    n_rotamers_to_build_per_brt_offsets = _ti32([0] * 6)

    nrots = compiled.count_expanded_rotamers(
        nchi_for_buildable_restype,
        rottable_set_for_buildable_restype,
        dun_params.nchi_for_table_set,
        chi_expansion_for_buildable_restype,
        non_dunbrack_expansion_counts_for_buildable_restype,
        n_expansions_for_brt,
        expansion_dim_prods_for_brt,
        n_rotamers_to_build_per_brt,
        n_rotamers_to_build_per_brt_offsets,
    )
    assert nrots == 200
    n_expansions_for_brt_gold = numpy.array([9, 54, 1, 9, 9, 18], dtype=numpy.int32)
    expansion_dim_prods_for_brt_gold = numpy.array(
        [
            [3, 1, 1, 1],
            [18, 1, 0, 0],
            [1, 1, 0, 0],
            [3, 1, 0, 0],
            [3, 1, 0, 0],
            [6, 2, 1, 0],
        ],
        dtype=numpy.int32,
    )
    n_rotamers_to_build_per_brt_gold = numpy.array(
        [18, 108, 2, 18, 18, 36], dtype=numpy.int32
    )
    n_rotamers_to_build_per_brt_offsets_gold = numpy.array(
        [0, 18, 126, 128, 146, 164], dtype=numpy.int32
    )

    numpy.testing.assert_equal(n_expansions_for_brt_gold, n_expansions_for_brt.cpu())
    numpy.testing.assert_equal(
        expansion_dim_prods_for_brt_gold, expansion_dim_prods_for_brt.cpu()
    )
    numpy.testing.assert_equal(
        n_rotamers_to_build_per_brt_gold, n_rotamers_to_build_per_brt.cpu()
    )
    numpy.testing.assert_equal(
        n_rotamers_to_build_per_brt_offsets_gold,
        n_rotamers_to_build_per_brt_offsets.cpu(),
    )


@pytest.mark.parametrize(
    "widths", [[18, 108, 2, 18, 18, 36], [0, 18, 0, 515, 1, 0], [0, 0], []]
)
def test_map_from_rotamer_index_to_brt(torch_device, widths):
    sizes = torch.tensor(widths, dtype=torch.int32, device=torch_device)
    offsets = sizes.cumsum(0, dtype=torch.int32) - sizes
    owners = sizes.new_full((sum(widths),), -1)
    get_compiled().map_from_rotamer_index_to_brt(offsets, owners)
    assert owners.tolist() == [i for i, n in enumerate(widths) for _ in range(n)]


def test_cutoff_counts_every_eligible_prefix(torch_device):
    # Exclusive prefixes equal to the limit count, even after an earlier
    # prefix exceeded it. The middle segment is empty.
    widths = torch.tensor([4, 0, 2], dtype=torch.int32, device=torch_device)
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
    def _ti32(the_list):
        return torch.tensor(the_list, dtype=torch.int32, device=torch_device)

    compiled = get_compiled()
    resolver = DunbrackParamResolver.from_database(
        default_database.scoring.dun, torch_device
    )
    dun_params = resolver.sampling_db

    # look, we're going to use phe but treat it like tyr.
    # why? why not just use tyr? Because I already have all the numbers
    # for phe, and I don't have the numbers for tyr and because the
    # code does not care at all that we are adding an extra chi to phe.
    # The code says "you want phe with an extra chi, you got it" and
    # maybe that's becuse you're modeling a weird phe + phosphate group
    # or something.
    (phe,) = table_indices(resolver, ("PHE",), torch_device)
    rottable_set_for_buildable_restype = _ti32([[0, phe]])
    chi_expansion_for_buildable_restype = _ti32([[1, 1, 0, 0]])
    non_dunbrack_expansion_for_buildable_restype = torch.tensor(
        numpy.array([[[numpy.nan, numpy.nan], [numpy.nan, numpy.nan], [0.25, 1.25]]]),
        dtype=torch.float32,
        device=torch_device,
    )
    nchi_for_buildable_restype = _ti32([3])

    # sample on a grid point so we can read off the correct answers
    # from the database file itself
    backbone_dihedrals = torch.tensor(
        numpy.pi / 180 * numpy.array([-110, 140]),
        dtype=torch.float32,
        device=torch_device,
    )

    n_rotamers_to_build_per_brt_offsets = _ti32([0])
    brt_for_rotamer = _ti32([0] * 18 * 9)
    n_expansions_for_brt = _ti32([18])
    expansion_dim_prods_for_brt = _ti32([[6, 2, 1]])
    chi_for_rotamers = torch.zeros(
        (18 * 9, 3), dtype=torch.float32, device=torch_device
    )

    compiled.sample_chi_for_rotamers(
        dun_params.rotameric_mean_tables,
        dun_params.rotameric_sdev_tables,
        dun_params.rotmean_table_sizes,
        dun_params.rotmean_table_strides,
        dun_params.rotameric_meansdev_tableset_offsets,
        dun_params.rotameric_bb_start,
        dun_params.rotameric_bb_step,
        dun_params.rotameric_bb_periodicity,
        dun_params.rotameric_bb_source_start,
        dun_params.rotameric_bb_is_mirrored,
        dun_params.sorted_rotamer_2_rotamer,
        dun_params.nchi_for_table_set,
        rottable_set_for_buildable_restype,
        chi_expansion_for_buildable_restype,
        non_dunbrack_expansion_for_buildable_restype,
        nchi_for_buildable_restype,
        backbone_dihedrals,
        n_rotamers_to_build_per_brt_offsets,
        brt_for_rotamer,
        n_expansions_for_brt,
        dun_params.n_rotamers_for_tableset_offsets,
        expansion_dim_prods_for_brt,
        chi_for_rotamers,
    )

    # PHE -110 140 0 3 1 0 0 0.18027    -66.8   93   0 0 8.4  8.1 0 0
    # PHE -110 140 0 2 1 0 0 0.165068   178.4   78.2 0 0 10.5 8   0 0
    # PHE -110 140 0 3 2 0 0 0.116819   -66.8  119.6 0 0 8.4  8.1 0 0
    # PHE -110 140 0 3 3 0 0 0.109428   -66.8  -26.6 0 0 8.4  8.7 0 0
    # PHE -110 140 0 3 4 0 0 0.0965739  -66.8    2.1 0 0 8.4  8.4 0 0
    # PHE -110 140 0 3 5 0 0 0.0861078  -66.8   35.2 0 0 8.4  9.3 0 0
    # PHE -110 140 0 3 6 0 0 0.0823506  -66.8   71   0 0 8.4  6.8 0 0
    # PHE -110 140 0 2 2 0 0 0.0801794  178.4  101   0 0 10.5 6.7 0 0
    # PHE -110 140 0 2 6 0 0 0.0376458  178.4  54.5  0 0 10.5 7   0 0

    chi1_means = numpy.array(
        [-66.8, 178.4, -66.8, -66.8, -66.8, -66.8, -66.8, 178.4, 178.4]
    )
    chi2_means = numpy.array([93, 78.2, 119.6, -26.6, 2.1, 35.2, 71, 101, 54.5])
    chi1_sdevs = numpy.array([8.4, 10.5, 8.4, 8.4, 8.4, 8.4, 8.4, 10.5, 10.5])
    chi2_sdevs = numpy.array([8.1, 8, 8.1, 8.7, 8.4, 9.3, 6.8, 6.7, 7])
    chi_for_rotamers_gold = numpy.zeros((18 * 9, 3), dtype=numpy.float32)
    ar162 = numpy.arange(162, dtype=int)
    chi_for_rotamers_gold[:, 0] = chi1_means[ar162 // 18]
    chi_for_rotamers_gold[:, 1] = chi2_means[ar162 // 18]
    chi1sd_minus = ar162 % 18 < 6
    chi1sd_plus = ar162 % 18 >= 12
    chi_for_rotamers_gold[chi1sd_minus, 0] -= chi1_sdevs[ar162 // 18][chi1sd_minus]
    chi_for_rotamers_gold[chi1sd_plus, 0] += chi1_sdevs[ar162 // 18][chi1sd_plus]
    chi2sd_minus = ar162 % 6 < 2
    chi2sd_plus = ar162 % 6 >= 4
    chi_for_rotamers_gold[chi2sd_minus, 1] -= chi2_sdevs[ar162 // 18][chi2sd_minus]
    chi_for_rotamers_gold[chi2sd_plus, 1] += chi2_sdevs[ar162 // 18][chi2sd_plus]
    chi_for_rotamers_gold *= numpy.pi / 180

    chi_for_rotamers_gold[ar162 % 2 == 0, 2] = 0.25
    chi_for_rotamers_gold[ar162 % 2 == 1, 2] = 1.25

    numpy.testing.assert_allclose(
        chi_for_rotamers_gold, chi_for_rotamers.cpu(), atol=1e-5, rtol=1e-5
    )


def test_package_samples_for_output(default_database, ubq_pdb, torch_device):
    dun_sampler = create_dunbrack_sampler_from_database(
        default_database, device=torch_device
    )

    p1 = no_termini_pose_stack_from_pdb(
        ubq_pdb, torch_device, residue_start=5, residue_end=11
    )
    p2 = no_termini_pose_stack_from_pdb(
        ubq_pdb, torch_device, residue_start=1, residue_end=8
    )
    pose_stack = PoseStackBuilder.from_poses([p1, p2], device=torch_device)
    pbt = pose_stack.packed_block_types

    palette = PackerPalette()
    task = PackerTask(pose_stack, palette)
    task.add_conformer_sampler(dun_sampler)
    task.restrict_to_repacking()
    task = SetPackerTask.from_packer_task(task)

    ################ contents of sample_chi_for_poses

    for rt in pose_stack.packed_block_types.active_block_types:
        dun_sampler.annotate_residue_type(rt)
    dun_sampler.annotate_packed_block_types(pose_stack.packed_block_types)

    self_ind_in_packer_task = task.conformer_sampler_index[id(dun_sampler)]

    # the subset of blocktypes which are allowed at the positions and
    # for which the block-level tasks include this DunbrackChiSampler
    # the "Dunbrack allowed" restypes
    is_dun_allowed_gbt = torch.logical_and(
        task.per_block_conformer_sampler_allowed[
            task.cons_bt_pose, task.cons_bt_block, self_ind_in_packer_task
        ],
        task.is_cons_bt_allowed,
    )
    dun_allowed_bt_to_gbt = torch.nonzero(is_dun_allowed_gbt, as_tuple=True)[0]

    n_gbt_total = task.cons_bt_pose.shape[0]
    pbt = pose_stack.packed_block_types

    # the source block for each dun-allowed block type
    dun_allowed_bt_block = task.global_block_ind_for_considered_block_types[
        dun_allowed_bt_to_gbt
    ]

    # the dunbrack-assigned table index for each dun-allowed block type;
    # -1 if the block type is not built by any dunbrack table;
    # TO DO: if the BLT holds a boolean vector for considered block types,
    # then we just know what the dun-rot-inds are for each PBT-assigned
    # block type index.
    dun_allowed_bt = task.cons_bt_block_type[dun_allowed_bt_to_gbt]
    rottable_set_for_dun_allowed_bts = pbt.dun_sampler_cache.rottable_set_for_bt[
        dun_allowed_bt
    ]

    inds_of_phi = dun_sampler.atom_indices_for_backbone_dihedral(pose_stack, 0).reshape(
        -1, 4
    )
    inds_of_psi = dun_sampler.atom_indices_for_backbone_dihedral(pose_stack, 1).reshape(
        -1, 4
    )

    # what is the subset of dun-allowed block types that are buildable by the Dunbrack library?
    is_dun_allowed_bt_bbt = rottable_set_for_dun_allowed_bts != -1

    dun_allowed_bt_that_are_bbt = torch.nonzero(is_dun_allowed_bt_bbt, as_tuple=True)[0]
    bbt_to_gbt_torch = dun_allowed_bt_to_gbt[dun_allowed_bt_that_are_bbt]
    rottable_set_for_bbt = rottable_set_for_dun_allowed_bts[dun_allowed_bt_that_are_bbt]
    block_type_ind_for_bbt = dun_allowed_bt[dun_allowed_bt_that_are_bbt]

    # the "indices" of the blocks that the block types we will be building come
    # from, assuming we are colapsing the n_sys x max_n_blocks into a single
    # numbering. We will need to keep this array as it will be used by the
    # caller to understand what block types we are defining samples for.
    # We will shortly be renumbering the residues to talk about only the ones
    # that we will build rotamers for: BBT = "buildable block type"
    block_for_bbt = dun_allowed_bt_block[dun_allowed_bt_that_are_bbt]

    global_block_ind_for_bubl, bubl_for_bbt = torch.unique(
        block_for_bbt, return_inverse=True
    )
    global_block_ind_for_bubl = global_block_ind_for_bubl.to(torch.int64)

    # There are two things we need to know about each BBT:
    # 1. what BUildable-BLock index did it come from? (not all blocks are buildable,
    #    and we only care about the subset that are. When we call "unique" above,
    #    that reduces our focus to the subset of all blocks to the ones that are
    #    buildable; later, when we measure phi/psi, we will only measure phi/psi
    #    for the subset that are buildable.)
    # 2. what rottable set does the Dunbrack library assign to it?
    # We will put them together into a single tensor.
    bubl_and_rottable_set_for_bbt = (
        torch.cat(
            (
                bubl_for_bbt.reshape(-1, 1),
                rottable_set_for_bbt.reshape(-1, 1),
            ),
            dim=1,
        )
        .to(torch.int32)
        .to(device=dun_sampler.device)
    )

    n_sampling_blocks = global_block_ind_for_bubl.shape[0]

    # map the residue-numbered list of dihedral angles to their positions in
    # the set of residues that the Dunbrack library will provide chi samples for
    dihedral_atom_inds = torch.full(
        (2 * n_sampling_blocks, 4), -1, dtype=torch.int32, device=dun_sampler.device
    )
    dihedral_atom_inds[
        2
        * torch.arange(n_sampling_blocks, dtype=torch.int64, device=dun_sampler.device),
        :,
    ] = inds_of_phi[global_block_ind_for_bubl, :]
    dihedral_atom_inds[
        2
        * torch.arange(n_sampling_blocks, dtype=torch.int64, device=dun_sampler.device)
        + 1,
        :,
    ] = inds_of_psi[global_block_ind_for_bubl, :]

    n_dihe_for_block = torch.full(
        (n_sampling_blocks,), 2, dtype=torch.int32, device=dun_sampler.device
    )
    dihedral_offset_for_block = 2 * torch.arange(
        n_sampling_blocks, dtype=torch.int32, device=dun_sampler.device
    )

    n_bbts = dun_allowed_bt_that_are_bbt.shape[0]

    max_n_chi = pose_stack.packed_block_types.dun_sampler_cache.max_n_chi

    chi_expansion_for_gbt = task.per_block_chi_expansion[
        task.cons_bt_pose, task.cons_bt_block, task.cons_bt_which_block_type
    ]

    chi_expansion_for_bbt = (chi_expansion_for_gbt[dun_allowed_bt_to_gbt])[
        dun_allowed_bt_that_are_bbt
    ]

    # ok, we'll go to the block types and look at their protonation
    # state expansions and we'll put that information into the
    # chi_expansions_for_buildable_restype tensor

    # Treat all residues as buried (index 1). Burial classification is not
    # yet implemented; treating everything as buried is the conservative
    # choice (more rotamers).
    sc = pbt.dun_sampler_cache

    # Use total chi count per residue type (Dunbrack chis + proton chis)
    # rather than only the Dunbrack library's nchi. The C++ kernel loops
    # over indices [n_dun_chi .. n_chi) to sample non-Dunbrack (proton)
    # chis; if n_chi == n_dun_chi that loop never runs.
    n_chi_for_bbt = (
        (sc.chi_defining_atom[block_type_ind_for_bbt] >= 0).sum(dim=1).to(torch.int32)
    )

    non_dunbrack_expansion_counts_for_bbt = sc.non_dunbrack_sample_counts[
        block_type_ind_for_bbt, :, 1  # dim2: burial state (0=exposed, 1=buried)
    ]

    # treat all residues as buried (index 1)
    non_dunbrack_expansion_for_bbt = sc.non_dunbrack_samples[
        block_type_ind_for_bbt, :, 1  # dim2: burial state (0=exposed, 1=buried)
    ]

    # Rosetta defaults (buried): rotameric=0.98, semi-rotameric=0.95.
    # Based on testing (alf) semi-rot should also be 0.98
    # Table sets are ordered rotameric-first; semi-rotameric sets start at
    # index n_rotameric_sets.
    n_rotameric_sets = int(
        dun_sampler.dun_param_resolver.rotameric_table_indices["dun_table_name"].max()
        + 1
    )
    is_semi = bubl_and_rottable_set_for_bbt[:, 1].to(torch.int64) >= n_rotameric_sets
    prob_cumsum_limit_for_bbt = torch.where(
        is_semi,
        torch.full((n_bbts,), 0.98, dtype=torch.float32, device=dun_sampler.device),
        torch.full((n_bbts,), 0.98, dtype=torch.float32, device=dun_sampler.device),
    )

    # the sampled chi returned are a tuple containing info for BBTs:
    # these have to be mapped back to info for GBTs, which is handled
    # in the next step
    sampled_chi = dun_sampler.launch_rotamer_building(
        pose_stack.coords.reshape(-1, 3),
        n_dihe_for_block,
        dihedral_offset_for_block,
        dihedral_atom_inds,
        bubl_and_rottable_set_for_bbt,
        chi_expansion_for_bbt,
        non_dunbrack_expansion_for_bbt,
        non_dunbrack_expansion_counts_for_bbt,
        prob_cumsum_limit_for_bbt,
        nchi_for_buildable_restype=n_chi_for_bbt,
    )

    n_rots_for_bbt = sampled_chi[0]
    chi_for_rotamers = sampled_chi[3]
    n_rots = chi_for_rotamers.shape[0]

    results = dun_sampler.package_samples_for_output(
        pbt,
        task,
        n_gbt_total,
        bbt_to_gbt_torch,
        block_type_ind_for_bbt,
        max_n_chi,
        sampled_chi,
    )
    (
        n_rots_for_gbt,
        gbt_for_rotamer,
        chi_defining_atom_for_rotamer,
        chi_for_rotamers,
    ) = results

    all_considered_restypes = task.cons_bt_block_type.cpu().numpy()
    offsets_for_gbt = exclusive_cumsum(n_rots_for_gbt)

    n_rots_for_gbt_gold = numpy.zeros(
        all_considered_restypes.shape[0], dtype=numpy.int32
    )

    n_rots_for_gbt_gold = numpy.zeros(
        all_considered_restypes.shape[0], dtype=numpy.int32
    )

    dun_allowed_bt_to_gbt_np = dun_allowed_bt_to_gbt.cpu().numpy()
    n_rots_for_gbt_gold[
        dun_allowed_bt_to_gbt_np[is_dun_allowed_bt_bbt.cpu().numpy()]
    ] = n_rots_for_bbt.cpu().numpy()

    rt_for_rot_gold = numpy.zeros((n_rots + 1,), dtype=numpy.int32)
    offsets_for_gbt_np = offsets_for_gbt.cpu().numpy()
    for _i, rotamer in enumerate(offsets_for_gbt_np):
        rt_for_rot_gold[rotamer] += 1
    rt_for_rot_gold = rt_for_rot_gold[:-1]  # lop off the "last" rotamer
    rt_for_rot_gold = numpy.cumsum(rt_for_rot_gold) - 1

    assert results[0].device == torch_device
    assert results[1].device == torch_device
    assert results[2].device == torch_device
    assert results[3].device == torch_device

    numpy.testing.assert_equal(n_rots_for_gbt_gold, results[0].cpu().numpy())
    numpy.testing.assert_equal(rt_for_rot_gold, results[1].cpu().numpy())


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
    task = PackerTask(pose, PackerPalette())
    task.add_conformer_sampler(sampler)
    task.restrict_to_repacking()
    set_task = SetPackerTask.from_packer_task(task)
    with pytest.raises(ValueError, match="device"):
        sampler.sample_chi_for_poses(pose, set_task)
