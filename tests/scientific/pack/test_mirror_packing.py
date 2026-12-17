"""Mirror packing must preserve full conformers and their interaction energies."""

from itertools import permutations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from tests.scientific.score.dunbrack import sample_missing_backbone
from tests.scientific.score.mirror import build_mirror_rotamers, mirror_pose
from tmol_core.pack.samplers import IncludeCurrentSampler
from tmol_core.pack.task import PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy


def full_conformer_groups(pose, rotamers):
    pbt = pose.packed_block_types
    elements = {a.name: a.element for a in pbt.chem_db.atom_types}
    metadata = []
    for rt in pbt.active_block_types:
        names = tuple(sorted(rt.atom_to_idx))
        indices = np.array([rt.atom_to_idx[n] for n in names])
        atom_types = {a.name: a.atom_type for a in rt.atoms}
        neighbors = {}
        for first, second, *_ in rt.bonds:
            neighbors.setdefault(first, set()).add(second)
            neighbors.setdefault(second, set()).add(first)
        equivalent_h = {}
        heavy = []
        for index, name in enumerate(names):
            if elements[atom_types[name]] != "H":
                heavy.append(index)
            else:
                # Only indistinguishable H atoms attached to the same named
                # neighbors and having the same chemical atom type may swap.
                equivalent_h.setdefault(
                    (tuple(sorted(neighbors[name])), atom_types[name]), list()
                ).append(index)
        metadata.append((names, indices, heavy, list(equivalent_h.values())))
    coords = to_numpy(rotamers.coords)
    groups = {}
    for index, (block, ti, offset) in enumerate(
        zip(
            rotamers.block_ind_for_rot.tolist(),
            rotamers.block_type_ind_for_rot.tolist(),
            rotamers.coord_offset_for_rot.tolist(),
        )
    ):
        names, indices, heavy, hydrogen_groups = metadata[ti]
        groups.setdefault((block, names), list()).append(
            (index, coords[offset + indices], heavy, hydrogen_groups)
        )
    return groups


def mirror_rotamer_permutation(left, right):
    a_groups, b_groups = full_conformer_groups(*left), full_conformer_groups(*right)
    assert a_groups.keys() == b_groups.keys()
    mapping = np.full(len(left[1].block_ind_for_rot), -1, dtype=np.int64)
    for key in a_groups:
        a_rows, b_rows = a_groups[key], b_groups[key]
        assert len(a_rows) == len(b_rows), key
        a = np.array([row[1] for row in a_rows])
        b = -np.array([row[1] for row in b_rows])
        heavy, h_groups = a_rows[0][2:]
        cost = cdist(
            a[:, heavy].reshape(len(a), -1),
            b[:, heavy].reshape(len(b), -1),
            metric="sqeuclidean",
        )
        for group in h_groups:
            # These canonical fixtures have at most three equivalent H atoms.
            assert len(group) <= 3
            alternatives = [
                cdist(
                    a[:, group].reshape(len(a), -1),
                    b[:, perm].reshape(len(b), -1),
                    metric="sqeuclidean",
                )
                for perm in permutations(group)
            ]
            cost += np.minimum.reduce(alternatives)
        rows, columns = linear_sum_assignment(cost)
        paired_b = b[columns].copy()
        for group in h_groups:
            permuted = np.array(list(permutations(group)))
            errors = np.square(
                a[rows][:, None, group, :] - b[columns][:, permuted, :]
            ).sum(axis=(2, 3))
            choice = errors.argmin(axis=1)
            paired_b[:, group] = b[columns][:, permuted, :][
                np.arange(len(rows)), choice
            ]
        np.testing.assert_allclose(
            a[rows],
            paired_b,
            atol=1e-4,
            rtol=0,
            err_msg=f"Block {key[0]} full-atom mirror mismatch",
        )
        for first, second in zip(rows, columns):
            mapping[a_rows[first][0]] = b_rows[second][0]
    assert np.array_equal(np.sort(mapping), np.arange(len(mapping)))
    return mapping


@pytest.mark.parametrize("expanded", [False, True])
def test_mirror_library_conformer_counts_and_heavy_geometry(
    api, default_database, device, expanded
):
    database = default_database.with_symmetric_gly()
    pairs = [
        build_mirror_rotamers(api, database, device, side, expanded=expanded)
        for side in ("l", "d")
    ]
    left, right = [full_conformer_groups(*pair) for pair in pairs]
    assert left.keys() == right.keys()
    counts = {
        key[0]: (len(left[key]), len(right[key]))
        for key in left
        if len(left[key]) != len(right[key])
    }
    assert not counts, f"Reflected conformer counts differ by block: {counts}"
    for key in left:
        a = np.array([r[1][r[2]] for r in left[key]])
        b = np.array([r[1][r[2]] for r in right[key]])
        # A one-to-one assignment preserves multiplicity; nearest-neighbor
        # reuse would hide missing states. Hydrogens with equivalent chemistry
        # can exchange names under reflection, so compare named heavy atoms.
        cost = cdist(a.reshape(len(a), -1), -b.reshape(len(b), -1))
        rows, columns = linear_sum_assignment(cost)
        np.testing.assert_allclose(
            a[rows],
            -b[columns],
            atol=1e-4,
            rtol=0,
            err_msg=f"Block {key[0]} offered a nonmirrored conformer",
        )


@pytest.mark.parametrize("side", ["l", "d"])
def test_glycine_hydrogens_remain_on_opposite_sides_of_the_backbone(
    api, default_database, device, side
):
    pose, rotamers = build_mirror_rotamers(api, default_database, device, side)
    coords = to_numpy(rotamers.coords)
    checked = 0
    for ti, offset in zip(
        rotamers.block_type_ind_for_rot.tolist(),
        rotamers.coord_offset_for_rot.tolist(),
    ):
        rt = pose.packed_block_types.active_block_types[ti]
        if rt.base_name != "GLY":
            continue
        xyz = coords[
            offset
            + np.array([rt.atom_to_idx[n] for n in ("CA", "N", "C", "HA2", "HA3")])
        ]
        ca, n, c, h2, h3 = xyz
        normal = np.cross(n - ca, c - ca)
        assert np.dot(normal, h2 - ca) * np.dot(normal, h3 - ca) < 0
        assert np.linalg.norm(h2 - h3) > 1.6
        np.testing.assert_allclose(
            np.linalg.norm(xyz[3:] - ca, axis=1), 1.09, rtol=0, atol=0.01
        )
        checked += 1
    assert checked >= 12


def test_mirrored_conformers_have_the_same_per_term_packing_energies(
    api, backend, default_database, device
):
    database = default_database.with_symmetric_gly()
    pairs = [build_mirror_rotamers(api, database, device, side) for side in ("l", "d")]
    mapping = mirror_rotamer_permutation(*pairs)
    inverse = np.argsort(mapping)
    score = api.beta2016_score_function(device=device, param_db=database)

    def dense(indices, values, permutation=None):
        table = np.zeros((1, len(mapping), len(mapping)), dtype=values.dtype)
        if permutation is not None:
            indices = indices.copy()
            indices[1:] = permutation[indices[1:]]
        np.add.at(table, tuple(indices), values)
        assert np.isfinite(table).all()
        return table

    # Compare every raw energy lane after mapping D indices back to L order.
    left, right = [backend.rotamer_channels(score, *pair) for pair in pairs]
    checked = []
    for (name, a, i), (other, b, j) in zip(left, right, strict=True):
        assert name == other
        np.testing.assert_allclose(
            dense(i, a), dense(j, b, inverse), atol=5e-4, rtol=5e-5, err_msg=str(name)
        )
        checked.append(name)
    assert sorted(checked, key=str) == sorted(score.all_score_types(), key=str)


def test_single_position_mirror_packing_reaches_the_enumerated_minimum(
    api, backend, default_database, device
):
    database = default_database.with_symmetric_gly()
    score = api.beta2016_score_function(device=device, param_db=database)
    runtime = get_runtime()

    def current_task(pose):
        task = PackerTask(pose)
        task.per_block_is_block_type_allowed &= (
            task.per_block_considered_block_types_is_orig
        )
        task.add_conformer_sampler(IncludeCurrentSampler())
        return task

    def build(pose, task):
        return api.pack.build_rotamers(
            pose, SetPackerTask.from_packer_task(task), database.chemical
        )

    packed_pairs, minima = [], []
    for side in ("l", "d"):
        pose = mirror_pose(side, database, device)
        task = current_task(pose)
        # Leave one semirotameric PHE free so every option can be enumerated.
        block = next(
            b
            for b in range(pose.max_n_blocks)
            if pose.block_type(0, b).dunbrack_reference == "PHE"
        )
        mask = np.zeros(task.is_real_block.shape, bool)
        mask[0, block] = True
        task.add_conformer_sampler_by_block_mask(
            runtime.dunbrack_sampler(database, device=device), backend.array(mask)
        )
        built, rotamers = build(pose, task)
        choices = np.flatnonzero(to_numpy(rotamers.block_ind_for_rot) == block)
        assert len(choices) > 2
        whole = score.render_whole_pose_scoring_module(built)
        offset = int(built.block_coord_offset[0, block])
        n_atoms = built.block_type(0, block).n_atoms
        energies = []
        for start in to_numpy(rotamers.coord_offset_for_rot)[choices]:
            coords = runtime.scatter_set(
                built.coords,
                (0, slice(offset, offset + n_atoms)),
                rotamers.coords[start : start + n_atoms],
            )
            energies.append(float(whole(coords).sum()))
        assert np.isfinite(energies).all()
        minimum = min(energies)
        packed = api.pack_rotamers(pose, score, task)
        energy = score.render_whole_pose_scoring_module(packed)(packed.coords).sum()
        np.testing.assert_allclose(
            float(energy), minimum, atol=2e-3, rtol=1e-5, equal_nan=False
        )
        minima.append(minimum)
        packed_pairs.append(build(packed, current_task(packed)))

    np.testing.assert_allclose(*minima, atol=2e-3, rtol=1e-5, equal_nan=False)
    mirror_rotamer_permutation(*packed_pairs)


@pytest.mark.parametrize("expanded", [False, True])
def test_shared_missing_backbone_resolves_each_library_orientation(
    default_database, backend, expanded
):
    # ARG and DARG must each resolve the same missing backbone in their own frame.
    resolver = backend.dunbrack_tables(default_database)
    counts, _, brt, chi = sample_missing_backbone(
        backend, resolver, ("ARG", "DARG"), [4, 4], expanded=expanded
    )
    assert int(counts[0]) == int(counts[1]) > 1

    def circular(angles):
        return np.concatenate((np.cos(angles), np.sin(angles)), axis=1)

    left = circular(to_numpy(chi[brt == 0]))
    right = circular(-to_numpy(chi[brt == 1]))
    assert len(left) == len(right) == int(counts[0])
    rows, columns = linear_sum_assignment(cdist(left, right))
    np.testing.assert_allclose(
        left[rows], right[columns], atol=2e-5, rtol=0, strict=True, equal_nan=False
    )
