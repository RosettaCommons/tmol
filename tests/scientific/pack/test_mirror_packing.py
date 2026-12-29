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

_close = np.testing.assert_allclose


def _sqdist(a, b):
    return cdist(a.reshape(len(a), -1), b.reshape(len(b), -1), metric="sqeuclidean")


def full_conformer_groups(pose, rotamers):
    pbt = pose.packed_block_types
    elems = {a.name: a.element for a in pbt.chem_db.atom_types}
    meta = []
    for rt in pbt.active_block_types:
        names = tuple(sorted(rt.atom_to_idx))
        idx = np.array([rt.atom_to_idx[n] for n in names])
        atypes = {a.name: a.atom_type for a in rt.atoms}
        nbrs = {}
        for u, v, *_ in rt.bonds:
            nbrs.setdefault(u, set()).add(v)
            nbrs.setdefault(v, set()).add(u)
        equiv_h, heavy = {}, []
        for i, name in enumerate(names):
            if elems[atypes[name]] != "H":
                heavy.append(i)
            else:
                # Only indistinguishable H atoms sharing named neighbors and type swap.
                key = (tuple(sorted(nbrs[name])), atypes[name])
                equiv_h.setdefault(key, []).append(i)
        meta.append((names, idx, heavy, list(equiv_h.values())))
    coords, groups = to_numpy(rotamers.coords), {}
    cols = (
        rotamers.block_ind_for_rot.tolist(),
        rotamers.block_type_ind_for_rot.tolist(),
        rotamers.coord_offset_for_rot.tolist(),
    )
    for i, (blk, ti, off) in enumerate(zip(*cols)):
        names, idx, heavy, h_grps = meta[ti]
        groups.setdefault((blk, names), []).append(
            (i, coords[off + idx], heavy, h_grps)
        )
    return groups


def mirror_rotamer_permutation(left, right):
    ag, bg = full_conformer_groups(*left), full_conformer_groups(*right)
    assert ag.keys() == bg.keys()
    mapping = np.full(len(left[1].block_ind_for_rot), -1, dtype=np.int64)
    for key, a_rows in ag.items():
        b_rows = bg[key]
        assert len(a_rows) == len(b_rows), key
        a, b = np.array([r[1] for r in a_rows]), -np.array([r[1] for r in b_rows])
        heavy, h_grps = a_rows[0][2:]
        cost = _sqdist(a[:, heavy], b[:, heavy])
        for g in h_grps:
            assert len(g) <= 3  # Canonical fixtures have <=3 equivalent H atoms.
            cost += np.minimum.reduce(
                [_sqdist(a[:, g], b[:, p]) for p in permutations(g)]
            )
        rows, cols = linear_sum_assignment(cost)
        paired_b = b[cols].copy()
        for g in h_grps:
            cand = b[cols][:, np.array(list(permutations(g))), :]
            pick = np.square(a[rows][:, None, g, :] - cand).sum((2, 3)).argmin(1)
            paired_b[:, g] = cand[np.arange(len(rows)), pick]
        msg = f"Block {key[0]} full-atom mirror mismatch"
        _close(a[rows], paired_b, atol=1e-4, rtol=0, err_msg=msg)
        for u, v in zip(rows, cols):
            mapping[a_rows[u][0]] = b_rows[v][0]
    assert np.array_equal(np.sort(mapping), np.arange(len(mapping)))
    return mapping


@pytest.mark.parametrize("expanded", [False, True])
def test_mirror_library_conformer_counts_and_heavy_geometry(
    api, default_database, device, expanded
):
    db = default_database.with_symmetric_gly()
    built = [
        build_mirror_rotamers(api, db, device, s, expanded=expanded) for s in ("l", "d")
    ]
    left, right = [full_conformer_groups(*b) for b in built]
    assert left.keys() == right.keys()
    bad = {
        k[0]: (len(left[k]), len(right[k]))
        for k in left
        if len(left[k]) != len(right[k])
    }
    assert not bad, f"Reflected conformer counts differ by block: {bad}"
    for key in left:
        a = np.array([r[1][r[2]] for r in left[key]])
        b = np.array([r[1][r[2]] for r in right[key]])
        # One-to-one assignment preserves multiplicity on named heavy atoms.
        rows, cols = linear_sum_assignment(
            cdist(a.reshape(len(a), -1), -b.reshape(len(b), -1))
        )
        msg = f"Block {key[0]} offered a nonmirrored conformer"
        _close(a[rows], -b[cols], atol=1e-4, rtol=0, err_msg=msg)


@pytest.mark.parametrize("side", ["l", "d"])
def test_glycine_hydrogens_remain_on_opposite_sides_of_the_backbone(
    api, default_database, device, side
):
    pose, rots = build_mirror_rotamers(api, default_database, device, side)
    coords, checked = to_numpy(rots.coords), 0
    for ti, off in zip(
        rots.block_type_ind_for_rot.tolist(), rots.coord_offset_for_rot.tolist()
    ):
        rt = pose.packed_block_types.active_block_types[ti]
        if rt.base_name != "GLY":
            continue
        xyz = coords[
            off + np.array([rt.atom_to_idx[n] for n in ("CA", "N", "C", "HA2", "HA3")])
        ]
        ca, n, c, h2, h3 = xyz
        normal = np.cross(n - ca, c - ca)
        assert np.dot(normal, h2 - ca) * np.dot(normal, h3 - ca) < 0
        assert np.linalg.norm(h2 - h3) > 1.6
        _close(np.linalg.norm(xyz[3:] - ca, axis=1), 1.09, rtol=0, atol=0.01)
        checked += 1
    assert checked >= 12


def test_mirrored_conformers_have_the_same_per_term_packing_energies(
    api, backend, default_database, device
):
    db = default_database.with_symmetric_gly()
    pairs = [build_mirror_rotamers(api, db, device, side) for side in ("l", "d")]
    mapping = mirror_rotamer_permutation(*pairs)
    inv, score = np.argsort(mapping), api.beta2016_score_function(
        device=device, param_db=db
    )

    def dense(idx, vals, perm=None):
        tbl = np.zeros((1, len(mapping), len(mapping)), dtype=vals.dtype)
        if perm is not None:
            idx = idx.copy()
            idx[1:] = perm[idx[1:]]
        np.add.at(tbl, tuple(idx), vals)
        assert np.isfinite(tbl).all()
        return tbl

    # Compare every raw energy lane after mapping D indices back to L order.
    left, right = [backend.rotamer_channels(score, *pair) for pair in pairs]
    checked = []
    for (name, a, i), (other, b, j) in zip(left, right, strict=True):
        assert name == other
        _close(dense(i, a), dense(j, b, inv), atol=5e-4, rtol=5e-5, err_msg=str(name))
        checked.append(name)
    assert sorted(checked, key=str) == sorted(score.all_score_types(), key=str)


def test_single_position_mirror_packing_reaches_the_enumerated_minimum(
    api, backend, default_database, device
):
    db = default_database.with_symmetric_gly()
    score, rt = api.beta2016_score_function(device=device, param_db=db), get_runtime()

    def cur_task(pose):
        t = PackerTask(pose)
        t.per_block_is_block_type_allowed &= t.per_block_considered_block_types_is_orig
        t.add_conformer_sampler(IncludeCurrentSampler())
        return t

    def build(pose, task):
        return api.pack.build_rotamers(
            pose, SetPackerTask.from_packer_task(task), db.chemical
        )

    packed_pairs, minima = [], []
    for side in ("l", "d"):
        pose = mirror_pose(side, db, device)
        task = cur_task(pose)
        # Leave one semirotameric PHE free so every option can be enumerated.
        blk = next(
            b
            for b in range(pose.max_n_blocks)
            if pose.block_type(0, b).dunbrack_reference == "PHE"
        )
        mask = np.zeros(task.is_real_block.shape, bool)
        mask[0, blk] = True
        task.add_conformer_sampler_by_block_mask(
            rt.dunbrack_sampler(db, device=device), backend.array(mask)
        )
        built, rots = build(pose, task)
        choices = np.flatnonzero(to_numpy(rots.block_ind_for_rot) == blk)
        assert len(choices) > 2
        whole = score.render_whole_pose_scoring_module(built)
        off, na = (
            int(built.block_coord_offset[0, blk]),
            built.block_type(0, blk).n_atoms,
        )
        energies = [
            float(
                whole(
                    rt.scatter_set(
                        built.coords, (0, slice(off, off + na)), rots.coords[s : s + na]
                    )
                ).sum()
            )
            for s in to_numpy(rots.coord_offset_for_rot)[choices]
        ]
        assert np.isfinite(energies).all()
        minimum = min(energies)
        packed = api.pack_rotamers(pose, score, task)
        energy = score.render_whole_pose_scoring_module(packed)(packed.coords).sum()
        _close(float(energy), minimum, atol=2e-3, rtol=1e-5, equal_nan=False)
        minima.append(minimum)
        packed_pairs.append(build(packed, cur_task(packed)))

    _close(*minima, atol=2e-3, rtol=1e-5, equal_nan=False)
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

    def circular(a):
        return np.concatenate((np.cos(a), np.sin(a)), axis=1)

    left, right = circular(to_numpy(chi[brt == 0])), circular(-to_numpy(chi[brt == 1]))
    assert len(left) == len(right) == int(counts[0])
    rows, cols = linear_sum_assignment(cdist(left, right))
    _close(left[rows], right[cols], atol=2e-5, rtol=0, strict=True, equal_nan=False)
