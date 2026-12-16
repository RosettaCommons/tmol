"""Whole-pose and per-block regression scores against the original term baselines."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import DATA, term_baseline
from tmol_core.scoring.channels import TERM_CHANNELS, TERM_CLASSES


@pytest.fixture(
    params=[
        "ljlk",
        "elec",
        "hbond",
        "cartbonded",
        "disulfide",
        "backbone_torsion",
        "dunbrack",
        "lk_ball",
        "ref",
    ]
)
def term(request):
    return request.param


@pytest.fixture
def score(api, default_database, device, term):
    score = api.ScoreFunction(default_database, device=device)
    for channel in TERM_CHANNELS[term]:
        score.set_weight(api.ScoreType[channel], 1.0)
    return score


@pytest.fixture
def build_pose(api, backend, device, term):
    path = DATA / "pdb" / ("3plc.pdb" if term == "disulfide" else "1ubq.pdb")

    def build(*ranges):
        if not ranges:
            return api.pose_stack_from_file(
                path,
                device=device,
                optimize_hydrogens=False,
                missing_density_distance_threshold=0.0,
            )
        atoms = api.atom_array_from_file(path)
        starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
        parts = [atoms[starts[i] : starts[j]] for i, j in ranges]
        # A cut in a peptide exposes a gap, not a new chemical terminus.
        gaps = np.zeros((1, sum(j - i for i, j in ranges), 2), dtype=bool)
        offset = 0
        for i, j in ranges:
            gaps[0, offset, 0] = i > 0
            offset += j - i
            gaps[0, offset - 1, 1] = True
        return api.pose_stack_from_atom_array(
            struc.concatenate(parts),
            device=device,
            res_not_connected=backend.array(gaps),
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )

    return build


def _whole(score, pose, backend):
    scorer = score.render_whole_pose_scoring_module(pose)
    return backend.numpy(scorer(pose.coords, sum_terms=False, apply_weights=False))


def _blocks(score, pose, backend):
    scorer = score.render_block_pair_scoring_module(pose)
    return backend.numpy(scorer(pose.coords, sum_terms=False, apply_weights=False))


def test_whole_pose_scoring_10(api, backend, term, build_pose, score):
    batch = api.PoseStackBuilder.from_poses([build_pose()] * 10, device=backend.device)
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_whole_pose_scoring_10"),
        _whole(score, batch, backend),
        atol=1e-5,
        rtol=1e-3,
    )


def test_whole_pose_scoring_jagged(api, backend, term, build_pose, score):
    batch = api.PoseStackBuilder.from_poses(
        [build_pose(), build_pose((0, 50)), build_pose((20, 50))], device=backend.device
    )
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_whole_pose_scoring_jagged"),
        _whole(score, batch, backend),
        atol=1e-5,
        rtol=1e-3,
    )


def test_block_scoring_matches_whole_pose_scoring(backend, build_pose, score):
    pose = build_pose()
    np.testing.assert_allclose(
        _whole(score, pose, backend),
        _blocks(score, pose, backend).sum((2, 3)),
        atol=1e-5,
        rtol=1e-3,
    )


def test_block_scoring(backend, term, build_pose, score):
    ranges = {"disulfide": ((2, 4), (21, 23)), "hbond": ((6, 8), (10, 12))}
    pose = build_pose(*ranges.get(term, ((0, 4),)))
    np.testing.assert_allclose(
        term_baseline(TERM_CLASSES[term], "test_block_scoring"),
        _blocks(score, pose, backend),
        atol=1e-5,
        rtol=1e-3,
    )
