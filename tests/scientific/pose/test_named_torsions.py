"""Setting named torsions through each frontend's kinematics API."""

import numpy
import pytest

from tests.scientific.pose import real_coords
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest
from tmol_core.pose.query import get_named_torsions, get_torsion_names


@pytest.fixture
def pose_stack(api, device):
    return api.extended_pose_stack_from_sequences("AKLFG", device=device)


def c_to_n_fold_forest(pose_stack):
    """Fold forest rooting each single-chain pose at its last residue."""
    n_poses = pose_stack.n_poses
    edges = numpy.full((n_poses, 2, 4), -1, dtype=int)
    for pose in range(n_poses):
        last = int((pose_stack.block_type_ind64[pose] != -1).sum()) - 1
        edges[pose, 0] = [EdgeType.root_jump, -1, last, -1]
        edges[pose, 1] = [EdgeType.polymer, last, 0, -1]
    return FoldForest.from_edges(edges)


def test_set_named_torsions_roundtrip(api, pose_stack):
    before = real_coords(pose_stack)
    moved = api.kinematics.set_named_torsions(pose_stack, 0, 1, "chi1", 62.5)

    assert get_named_torsions(moved, 0, 1, "chi1") == pytest.approx(62.5, abs=1e-3)
    assert pose_stack.coords is not moved.coords
    assert get_named_torsions(pose_stack, 0, 1, "chi1") != pytest.approx(62.5, abs=1e-3)

    # rooting at the first residue leaves everything before the bond in place
    n_before = int(moved.block_coord_offset64[0, 1])
    numpy.testing.assert_allclose(
        real_coords(moved)[:n_before], before[:n_before], atol=1e-4
    )


def test_set_named_torsions_batch_roundtrip(api, pose_stack):
    blocks = [1, 2, 3]
    phis = [-57.0, -60.0, -63.0]
    psis = [-47.0, -45.0, -43.0]
    moved = api.kinematics.set_named_torsions(
        pose_stack, [0] * 3, blocks, ["phi"] * 3, phis
    )
    moved = api.kinematics.set_named_torsions(moved, [0] * 3, blocks, ["psi"] * 3, psis)

    for block, phi, psi in zip(blocks, phis, psis):
        measured = get_named_torsions(moved, 0, block)
        assert measured["phi"] == pytest.approx(phi, abs=1e-3)
        assert measured["psi"] == pytest.approx(psi, abs=1e-3)


@pytest.mark.parametrize(
    "blocks, targets", [([2, 2], [-61.0, -61.0]), ([2, -3], [-61.0, -72.0])]
)
def test_set_named_torsions_rejects_overlapping_targets(
    api, pose_stack, blocks, targets
):
    with pytest.raises(ValueError, match="duplicate torsion"):
        api.kinematics.set_named_torsions(pose_stack, [0, 0], blocks, "phi", targets)


def test_set_named_torsions_radians(api, pose_stack):
    target = numpy.radians(-71.0)
    moved = api.kinematics.set_named_torsions(
        pose_stack, 0, 2, "chi1", target, degrees=False
    )

    assert get_named_torsions(moved, 0, 2, "chi1", degrees=False) == pytest.approx(
        target, abs=1e-5
    )


def test_set_named_torsions_absent_torsion_raises(api, pose_stack):
    # the nterm patch removes the down connection, and phi along with it
    assert "phi" not in get_torsion_names(pose_stack, 0, 0)
    with pytest.raises(ValueError, match="no torsion"):
        api.kinematics.set_named_torsions(pose_stack, 0, 0, "phi", -60.0)


def test_set_named_torsions_undefined_torsion_raises(api, device):
    pose_stack = api.extended_pose_stack_from_sequences(
        "AKLFG", device=device, termini=False
    )

    # unpatched, residue 0 keeps phi, but it reaches a residue that is not there
    assert "phi" in get_torsion_names(pose_stack, 0, 0)
    assert numpy.isnan(get_named_torsions(pose_stack, 0, 0, "phi"))
    with pytest.raises(ValueError, match="undefined"):
        api.kinematics.set_named_torsions(pose_stack, 0, 0, "phi", -60.0)


def test_named_torsions_agree_across_fold_forests(api, pose_stack):
    reversed_ff = c_to_n_fold_forest(pose_stack)

    targets = {"phi": -61.0, "psi": -43.0, "chi1": 58.0}
    names, values = list(targets), list(targets.values())
    # The sixth positional argument selects the forest, even when it is None.
    default_moved = api.kinematics.set_named_torsions(
        pose_stack, 0, 2, names, values, None
    )
    reversed_moved = api.kinematics.set_named_torsions(
        pose_stack, 0, 2, names, values, reversed_ff
    )

    # both trees drive the torsion to the requested value
    for moved in (default_moved, reversed_moved):
        for name, target in targets.items():
            assert get_named_torsions(moved, 0, 2, name) == pytest.approx(
                target, abs=1e-3
            )

    # ... but they move opposite ends of the chain
    start = real_coords(pose_stack)
    forward, reverse = real_coords(default_moved), real_coords(reversed_moved)
    n_first = int(pose_stack.block_coord_offset64[0, 1])
    last_offset = int(pose_stack.block_coord_offset64[0, 4])
    numpy.testing.assert_allclose(forward[:n_first], start[:n_first], atol=1e-4)
    numpy.testing.assert_allclose(reverse[last_offset:], start[last_offset:], atol=1e-4)
    assert not numpy.allclose(forward, reverse, atol=1e-3)


def test_set_named_torsions_rejects_cutpoint_and_ring_closure_torsions(api, device):
    pose = api.extended_pose_stack_from_sequences("AKPLFG", device=device)

    # Proline chi3 spans the broken CD-N ring-closure bond; rotating CD cannot
    # move N to change the dihedral, whereas chi1 and chi2 round-trip cleanly.
    with pytest.raises(ValueError, match="not a bonded degree of freedom"):
        api.kinematics.set_named_torsions(pose, 0, 2, "chi3", 20.0)
    moved_pro = api.kinematics.set_named_torsions(pose, 0, 2, "chi1", 25.0)
    assert get_named_torsions(moved_pro, 0, 2, "chi1") == pytest.approx(25.0, abs=1e-2)

    # With a cutpoint between blocks 2 and 3, block 2 psi/omega and block 3 phi
    # cannot change their 4-atom dihedrals via a single bond phi_c DOF.
    edges = numpy.array(
        [
            [
                [EdgeType.root_jump, -1, 1, 0],
                [EdgeType.polymer, 1, 0, 0],
                [EdgeType.polymer, 1, 2, 0],
                [EdgeType.jump, 1, 4, 0],
                [EdgeType.polymer, 4, 3, 0],
                [EdgeType.polymer, 4, 5, 0],
            ]
        ],
        dtype=int,
    )
    ff = FoldForest.from_edges(edges)
    for block, name in ((2, "psi"), (2, "omega"), (3, "phi")):
        with pytest.raises(ValueError, match="not a bonded degree of freedom"):
            api.kinematics.set_named_torsions(pose, 0, block, name, -90.0, ff)
    moved_cut = api.kinematics.set_named_torsions(pose, 0, 3, "psi", 135.0, ff)
    assert get_named_torsions(moved_cut, 0, 3, "psi") == pytest.approx(135.0, abs=1e-2)
