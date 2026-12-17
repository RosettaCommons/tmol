"""Mirroring a peptide preserves each energy and reverses its coordinate gradient.

The symmetric glycine tables remove the backbone preference of achiral glycine.
"""

import numpy as np
import pytest

from tmol_core.pack.task import SetPackerTask
from tmol_core.runtime import to_numpy
from .mirror import mirror_atoms, mirror_pair, mirror_pose, mirror_task


@pytest.fixture
def symmetric_gly_db(default_database):
    return default_database.with_symmetric_gly()


def _scores_by_term(pose_stack, sfxn):
    module = sfxn.render_whole_pose_scoring_module(pose_stack)
    unweighted = to_numpy(module.unweighted_scores(pose_stack.coords))
    return {
        score_type: float(unweighted[i, 0])
        for i, score_type in enumerate(sfxn.all_score_types())
    }


def test_mirror_image_coordinates_are_exact_negations(api) -> None:
    """The fixtures are a mirror pair, so the comparison means what it says."""
    left = mirror_atoms(api, "l")
    right = mirror_atoms(api, "d")
    assert left.array_length() == right.array_length()
    np.testing.assert_allclose(left.coord, -right.coord, atol=1e-4)
    assert list(left.atom_name) == list(right.atom_name)


@pytest.mark.parametrize("hydrogen_policy", ["preserve", "rebuild"])
def test_mirror_image_scores_identically(
    api, symmetric_gly_db, device, hydrogen_policy
) -> None:
    left = mirror_pose("l", symmetric_gly_db, device, hydrogen_policy)
    right = mirror_pose("d", symmetric_gly_db, device, hydrogen_policy)
    sfxn = api.beta2016_score_function(device=device, param_db=symmetric_gly_db)

    left_scores = _scores_by_term(left, sfxn)
    right_scores = _scores_by_term(right, sfxn)

    def differs(left_value, right_value):
        tolerance = max(1e-4, 5e-5 * max(abs(left_value), abs(right_value)))
        return (
            not np.isfinite([left_value, right_value]).all()
            or abs(left_value - right_value) > tolerance
        )

    differing = {
        str(score_type): (left_scores[score_type], right_scores[score_type])
        for score_type in left_scores
        if differs(left_scores[score_type], right_scores[score_type])
    }
    assert (
        not differing
    ), f"terms differ between a structure and its mirror: {differing}"


def _paired_hydrogens(pose_stack):
    """``{(block, name): coordinate}`` of each hydrogen sharing its parent with
    exactly one other, outside glycine, one type for both images."""
    pbt = pose_stack.packed_block_types
    coords = to_numpy(pose_stack.coords[0])
    out = {}
    for block, ind in enumerate(pose_stack.block_type_ind[0].tolist()):
        if ind < 0:
            continue
        bt = pbt.active_block_types[ind]
        if bt.base_name == "GLY":
            continue
        is_h = to_numpy(pbt.atom_is_hydrogen[ind]).astype(bool)
        hydrogens_of = {}
        for a, b in bt.bond_indices:
            if is_h[b] and not is_h[a]:
                hydrogens_of.setdefault(int(a), []).append(int(b))
        offset = int(pose_stack.block_coord_offset[0, block])
        for hydrogens in hydrogens_of.values():
            if len(hydrogens) == 2:
                for h in hydrogens:
                    out[block, bt.atoms[h].name] = coords[offset + h]
    return out


def test_mirror_image_hydrogens_take_mirrored_names(symmetric_gly_db, device) -> None:
    """A CH2 or NH2 hydrogen placed on the D image sits where its L namesake's
    mirror does, though AtomWorks' dictionary names the D sites the other way.
    """
    left, right = (
        _paired_hydrogens(mirror_pose(side, symmetric_gly_db, device, "rebuild"))
        for side in ("l", "d")
    )
    assert left.keys() == right.keys()
    misplaced = {
        key: float(np.linalg.norm(left[key] + right[key]))
        for key in left
        if np.linalg.norm(left[key] + right[key]) > 0.3
    }
    assert not misplaced


def test_repacking_a_d_structure_keeps_it_d(api, symmetric_gly_db, device) -> None:
    """Repacking must not quietly turn a D residue into its L form.

    The rotamers a D residue is offered come from its own mirrored library, so
    a lookup that fell back to the L tables would either build no rotamers at
    all or place the sidechain as its mirror image. Only the handedness is
    checked: a tautomer or protonation state is a packing degree of freedom.
    """
    pose_stack = mirror_pose("d", symmetric_gly_db, device)
    before = _chirality(pose_stack)
    assert "d" in before, "fixture is not D"
    volumes_before = _alpha_volumes(pose_stack)
    assert volumes_before
    assert all(abs(v) > 0.2 for v in volumes_before.values())

    task = mirror_task(pose_stack, symmetric_gly_db)
    # Check every offered conformer, not just the winning input rotamer.
    rot_pose, rotamers = api.pack.build_rotamers(
        pose_stack, SetPackerTask.from_packer_task(task), symmetric_gly_db.chemical
    )
    coords = to_numpy(rotamers.coords)
    types = rot_pose.packed_block_types.active_block_types
    for index, (pose, block, bt, offset) in enumerate(
        zip(
            rotamers.pose_for_rot.tolist(),
            rotamers.block_ind_for_rot.tolist(),
            rotamers.block_type_ind_for_rot.tolist(),
            rotamers.coord_offset_for_rot.tolist(),
        )
    ):
        expected = volumes_before.get((pose, block))
        if expected is None:
            continue
        volume = _alpha_volume(coords, offset, types[bt])
        assert volume * expected > 0, f"rotamer {index} inverted the alpha stereocentre"

    sfxn = api.beta2016_score_function(device=device, param_db=symmetric_gly_db)
    repacked = api.pack_rotamers(pose_stack, sfxn, task)

    assert _chirality(repacked) == before
    volumes_after = _alpha_volumes(repacked)
    assert volumes_after.keys() == volumes_before.keys()
    for key, value in volumes_after.items():
        assert value * volumes_before[key] > 0, f"packed block {key} inverted chirality"

    total = sum(_scores_by_term(repacked, sfxn).values())
    assert np.isfinite(total)


def _chirality(pose_stack):
    """Handedness of every block, in order."""
    block_types = pose_stack.packed_block_types.active_block_types
    return [
        block_types[int(ind)].properties.polymer.sidechain_chirality
        for ind in pose_stack.block_type_ind[0]
        if int(ind) >= 0
    ]


def _alpha_volume(coords, offset, block_type):
    ca, n, c, cb = [
        coords[offset + block_type.atom_to_idx[name]] for name in ("CA", "N", "C", "CB")
    ]
    return float(np.dot(np.cross(n - ca, c - ca), cb - ca))


def _alpha_volumes(pose):
    coords = to_numpy(pose.coords)
    types = pose.packed_block_types.active_block_types
    result = {}
    for p in range(pose.n_poses):
        for b, ind in enumerate(pose.block_type_ind[p].tolist()):
            if ind < 0 or not {"CA", "N", "C", "CB"} <= types[ind].atom_to_idx.keys():
                continue
            result[p, b] = _alpha_volume(
                coords[p], int(pose.block_coord_offset[p, b]), types[ind]
            )
    return result


@pytest.mark.parametrize("block_pairs", [False, True])
def test_mirror_image_per_term_gradients(
    api, backend, symmetric_gly_db, device, block_pairs
):
    """Reflection reverses each coordinate gradient, including weighted pairs."""
    poses = mirror_pair(symmetric_gly_db, device)
    score = api.beta2016_score_function(device=device, param_db=symmetric_gly_db)
    render = (
        score.render_block_pair_scoring_module
        if block_pairs
        else score.render_whole_pose_scoring_module
    )
    shape = (1, poses[0].max_n_blocks, poses[0].max_n_blocks) if block_pairs else (1,)
    weights = backend.xp.linspace(
        0.5, 1.5, int(np.prod(shape)), dtype=backend.xp.float32
    ).reshape(shape)
    (left, left_g), (right, right_g) = [
        backend.channel_values_and_gradients(
            pose.coords, scorer=render(pose), weights=weights
        )
        for pose in poses
    ]
    for result in (left, right, left_g, right_g):
        assert np.isfinite(result).all()
    for i, term in enumerate(score.all_score_types()):
        np.testing.assert_allclose(
            left[i], right[i], rtol=5e-5, atol=1e-4, err_msg=str(term)
        )
        np.testing.assert_allclose(
            left_g[i], -right_g[i], rtol=2e-5, atol=2e-4, err_msg=str(term)
        )
