import pytest
import torch

import tmol
from tests.data import data_path
from tmol.database import ParameterDatabase
from tmol.pack import SetPackerTask, SidechainSampler, build_rotamers
from tmol.score._standard_terms import LKBallEnergyTerm, _lk_ball_args


@pytest.fixture(scope="module")
def lk_rotamers():
    cpu = torch.device("cpu")
    db = ParameterDatabase.get_default()
    pose = tmol.pose_stack_from_file(
        data_path("pdb", "1ubq.pdb"),
        device=cpu,
        residue_end=3,
        optimize_hydrogens=False,
        packer_seed=2026,
    )
    task = tmol.PackerTask(pose, tmol.PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(SidechainSampler.from_database(db, device=cpu))
    pose, rots = build_rotamers(
        pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
    )
    sf = tmol.ScoreFunction(db, device=cpu)
    sf.set_weight(tmol.ScoreType.lk_ball, 1.0)
    (term,) = sf.render_rotamer_scoring_module(
        pose, rots, _allow_mps_offload=False
    ).term_modules
    return term, rots, pose.packed_block_types


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@torch.no_grad()
def test_lk_ball_sparse_page_matches_individual_pairs(lk_rotamers, dtype):
    term, rots, types = lk_rotamers
    xyz = rots.coords.to(dtype, copy=True)
    reach = xyz.new_tensor(term.block_neighbor_cutoff)
    inside = reach.nextafter(xyz.new_tensor(0))
    outside = reach.nextafter(xyz.new_tensor(float("inf")))
    water = xyz.new_full((len(xyz), 4, 3), float("nan"))

    # Keep real atom types and count-pair topology. Isolate a single interblock
    # O/O interaction so that its exact x separation is also the box gap.
    def place(rot, distance, background):
        bt = types.active_block_types[int(rots.block_type_ind_for_rot[rot])]
        assert bt.n_atoms <= 32
        start = int(rots.coord_offset_for_rot[rot])
        oxygen = start + bt.atom_to_idx["O"]
        xyz[start : start + bt.n_atoms] = background
        xyz[oxygen] = 0
        xyz[oxygen, 0] = distance
        return oxygen

    left = int(rots.rot_offset_for_block[0, 0])  # MET against GLN
    right = int(rots.rot_offset_for_block[0, 1])
    gaps = (3, 3, 3, inside, reach, outside)
    assert int(rots.n_rots_for_block[0, 1]) >= len(gaps)
    assert rots.block_type_ind_for_rot[right : right + len(gaps)].unique().numel() == 1
    # Only the right side supplies waters. Its polar -> left occluder
    # direction must survive even though the opposite polar box is empty.
    place(left, 0, -30)
    atoms = [place(right + i, gap, 30) for i, gap in enumerate(gaps)]
    water[atoms, 0] = 0
    water[atoms[1:3], 0, 1] = 20  # Same near atom coordinates, moved live water.
    water[atoms[2], 1:, 1:] = -17  # Only y/z differ; x=NaN means absent.
    # Make entry into the distance gate visible even if the energy spline
    # rounds to zero one ULP below cutoff: live x, NaN y propagates in LK-ball.
    water[atoms[3:], 0, 1] = float("nan")

    common = (xyz, *term.common_parameters)
    params = term._static_tail_for_coords(xyz)[len(term.common_parameters) : -1]
    args = _lk_ball_args(common, params, True)

    def score(keys):
        values, actual_keys = LKBallEnergyTerm._score_ops.rotamer(
            *args, keys, waters=water
        )
        torch.testing.assert_close(actual_keys, keys, rtol=0, atol=0)
        return values

    # Cross the 2-pairs-per-rotamer precompute threshold. After an excluded
    # far pair, immediately revisit a near pair in the same cache row.
    order = [0, 1, 2, 3, 4, 5, 0]
    keys = torch.tensor(
        [[0, left, right + i] for i in order], device=xyz.device, dtype=torch.int32
    ).T.contiguous()
    cold = torch.cat([score(k.contiguous()) for k in keys.split(1, dim=1)], dim=1)
    assert cold[:, :3].isfinite().all() and cold[:, 0].any()
    assert cold[1, 0] != cold[1, 1]
    torch.testing.assert_close(cold[:, 1], cold[:, 2], rtol=0, atol=0)
    assert cold[:, 3].isnan().any()  # The nearest representable inside distance.
    assert not cold[:, 4:6].any()  # Exactly at cutoff and one ULP above.
    repeats = (2 * rots.n_rotamers_total + len(order) - 1) // len(order)
    torch.testing.assert_close(
        score(keys.repeat(1, repeats)),
        cold.repeat(1, repeats),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
