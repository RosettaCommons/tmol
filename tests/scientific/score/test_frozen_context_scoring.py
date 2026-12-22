"""Masked whole-pose scoring must equal whole-pose scoring.

Skipping pairs of frozen blocks removes an energy that cannot change while
those blocks are fixed, so a masked scorer plus the restored constant has to
reproduce the unmasked score and the gradients on movable atoms.
"""

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.pose.block_selection import select_blocks
from tmol_core.runtime import to_numpy
from tmol_core.scoring.score_function import normalized_movable_blocks
from .masks import atom_mask, block_mask


@pytest.fixture
def pose(api, device):
    return api.pose_stack_from_file(
        DATA / "pdb/1ubq.pdb",
        device=device,
        residue_start=0,
        residue_end=20,
        optimize_hydrogens=False,
    )


@pytest.fixture
def sfxn(api, device):
    return api.beta2016_score_function(device=device)


def _assert_close(actual, expected, *, rtol=1e-5, atol=1e-3):
    np.testing.assert_allclose(
        to_numpy(actual), to_numpy(expected), rtol=rtol, atol=atol, equal_nan=False
    )


@pytest.mark.parametrize(
    "blocks, shift",
    [
        pytest.param([5], 0, id="unchanged"),
        pytest.param([5], 0.25, id="movable"),
        pytest.param([0, 19], 0.3, id="distant"),
    ],
)
def test_masked_score_matches_whole_pose(backend, pose, sfxn, blocks, shift):
    """The offset stays valid even when distant movable blocks change."""
    full = sfxn.render_whole_pose_scoring_module(pose)
    masked = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=block_mask(pose, blocks)
    )
    coords = pose.coords
    if shift:
        moved = to_numpy(coords).copy()
        moved[to_numpy(atom_mask(pose, blocks))] += shift
        coords = backend.array(moved)
    _assert_close(masked(coords), full(coords))


def test_masked_gradients_match_on_movable_atoms(backend, pose, sfxn):
    atoms = to_numpy(atom_mask(pose, [5]))
    _, full = backend.score_and_grad(pose, sfxn)
    _, masked = backend.score_and_grad(pose, sfxn, movable_blocks=block_mask(pose, [5]))
    _assert_close(masked[atoms], full[atoms], rtol=1e-4, atol=1e-4)


def test_all_blocks_movable_is_a_no_op(pose, sfxn):
    mask = block_mask(pose, range(pose.max_n_blocks))
    masked = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mask)
    full = sfxn.render_whole_pose_scoring_module(pose)
    _assert_close(
        masked.offset, np.zeros_like(to_numpy(masked.offset)), rtol=0, atol=1e-4
    )
    _assert_close(masked(pose.coords), full(pose.coords), rtol=0, atol=1e-4)


def test_atom_mask_selects_the_same_blocks(pose, sfxn):
    def offset(mask):
        return sfxn.render_whole_pose_scoring_module(
            pose, movable_blocks=mask(pose, [5, 9])
        ).offset

    _assert_close(offset(atom_mask), offset(block_mask), rtol=0, atol=1e-4)


@pytest.mark.parametrize("sum_terms", [False, True])
@pytest.mark.parametrize("apply_weights", [False, True])
def test_masked_scoring_modes(pose, sfxn, sum_terms, apply_weights):
    full = sfxn.render_whole_pose_scoring_module(pose)
    masked = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=block_mask(pose, [5])
    )
    _assert_close(
        masked(pose.coords, sum_terms, apply_weights),
        full(pose.coords, sum_terms, apply_weights),
    )


def test_atom_mask_ignores_padding_in_a_heterogeneous_batch(backend, api, pose, device):
    short = select_blocks(pose, [0, 1, 2])
    batch = api.PoseStackBuilder.from_poses([short, pose], device=device)
    atoms = ~to_numpy(batch.real_atoms)
    # Exercise both ends of a block and the boundary to the next block.
    atoms[0, int(batch.block_coord_offset[0, 2]) - 1] = True
    atoms[1, int(batch.block_coord_offset[1, 7])] = True
    expected = np.zeros_like(to_numpy(batch.block_type_ind))
    expected[0, 1] = expected[1, 7] = 1
    actual = normalized_movable_blocks(batch, backend.array(atoms))
    np.testing.assert_array_equal(to_numpy(actual), expected, strict=True)


@pytest.mark.parametrize("blocks", [[5], []], ids=["one-movable", "all-frozen"])
def test_masked_block_pair_unweighted_entry_points(
    api, backend, pose, sfxn, default_database, blocks
):
    mask = block_mask(pose, blocks)
    single = api.ScoreFunction(default_database, device=pose.device)
    single.set_weight(api.ScoreType.fa_elec, 1.0)
    for score in (single, sfxn):
        scorer = score.render_block_pair_scoring_module(pose, movable_blocks=mask)
        lanes = scorer(pose.coords, sum_terms=False, apply_weights=False)
        _assert_close(
            scorer.unweighted_scores(pose.coords), lanes, rtol=1.3e-6, atol=1e-5
        )
        # Compare only the changing energy. Whole-pose scoring normally
        # adds back the frozen constant that block-pair scoring omits.
        whole = score.render_whole_pose_scoring_module(
            pose, movable_blocks=mask, include_frozen_energy=False
        )
        _assert_close(
            to_numpy(lanes).sum(axis=(-2, -1)), whole.unweighted_scores(pose.coords)
        )
        _, grad = backend.scorer_value_and_grad(scorer, pose.coords)
        _, expected = backend.scorer_value_and_grad(whole, pose.coords)
        # Metal rounds each whole-pose force contribution to a 2**-13 grid.
        atol = 1e-2 if backend.requested_device == "mps" else 1e-4
        _assert_close(grad, expected, rtol=1e-4, atol=atol)
        if not blocks:
            np.testing.assert_array_equal(grad, 0)
        if score is single:
            frozen = to_numpy(mask)[0] == 0
            assert not to_numpy(lanes)[..., frozen, :][..., frozen].any()
