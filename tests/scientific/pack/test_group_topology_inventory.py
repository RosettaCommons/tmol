"""Grouping must retain every covalent constraint, including non-tree edges."""

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.pack.conjugated import ConjugatedGroup, GroupSamplingTopology
from tmol_core.pack.correlation import (
    CorrelatedBlockGroup,
    correlated_groups_from_sample_dicts,
)
from tmol_core.pack.rotamer_set import _correlation_indices
from tmol_core.pack.samplers import ConjugatedChiSamplerBase
from tmol_core.pose.builder import _find_conjugated_groups, _lockstep_group_for_block
from tmol_core.runtime import to_numpy

_NS = SimpleNamespace
_eq = np.testing.assert_array_equal


def _group(pose=0, conn=0):
    return ConjugatedGroup(pose, (0, 1), ((0, conn, 1, 0),))


def _uaids(start):
    return [(i, -1, -1) for i in range(start, start + 4)]


def _i32(backend, values):
    return backend.array(values, np.int32)


def _assert_lockstep(pose, rots, backend, expected):
    actual = _lockstep_group_for_block(pose, rots)
    assert actual.device == backend.device
    _eq(to_numpy(actual), expected, strict=True)


def _pose_graph(n_blocks, conjugations, other_bonds, polymers, backend):
    edges = [(*e, True) for e in conjugations] + [(*e, False) for e in other_bonds]
    deg, ports = [0] * n_blocks, []
    for a, b, is_conj in edges:
        ac = deg[a]
        deg[a] += 1
        bc = deg[b]
        deg[b] += 1
        ports.append((a, ac, b, bc, is_conj))
    n_conn = [n + int(b in polymers) for b, n in enumerate(deg)]
    width = max(n_conn)
    conns = np.full((2, n_blocks, width, 2), -1, dtype=np.int32)
    conj = np.zeros((n_blocks, width), dtype=bool)
    for a, ac, b, bc, is_conj in ports:
        conns[:, a, ac], conns[:, b, bc] = (b, bc), (a, ac)
        conj[a, ac] = conj[b, bc] = is_conj
    arr, rng = backend.array, range(n_blocks)
    up = [deg[b] if b in polymers else -1 for b in rng]
    bts = [_NS(properties=_NS(polymer=_NS(is_polymer=b in polymers))) for b in rng]
    pbt = _NS(
        active_block_types=bts,
        conjugation_conn=arr(conj),
        n_conn=arr(n_conn),
        up_conn_inds=arr(up),
        down_conn_inds=arr([-1] * n_blocks),
    )
    pose = _NS(
        packed_block_types=pbt,
        n_poses=2,
        max_n_blocks=n_blocks,
        block_type_ind=arr([list(range(n_blocks))] * 2),
        inter_residue_connections=arr(conns),
    )
    return pose, ports


@pytest.mark.parametrize(
    "n_blocks,conjugations,other,polymers",
    [
        (4, [(0, 1), (1, 2), (1, 3)], [], {0}),
        (3, [(0, 1), (1, 2), (2, 0)], [], {0}),
        (2, [(0, 1), (0, 1)], [], {0}),
        (3, [(0, 1), (1, 2)], [(0, 2)], {0, 2}),
        (5, [(0, 1), (1, 2)], [(2, 3), (0, 4)], {0, 2}),
        (3, [(0, 1), (1, 2)], [], {0, 2}),
        (1, [(0, 0)], [], {0}),
    ],
)
def test_group_records_all_internal_and_external_bonds(
    n_blocks, conjugations, other, polymers, backend
):
    pose, ports = _pose_graph(n_blocks, conjugations, other, polymers, backend)
    groups = _find_conjugated_groups(pose)
    assert len(groups) == 2
    for pose_index, g in enumerate(groups):
        assert g.pose == pose_index
        internal, external = set(), set()
        for a, ac, b, bc, _ in ports:
            if a in g.blocks and b in g.blocks:
                internal.add(tuple(sorted(((a, ac), (b, bc)))))
            elif a in g.blocks or b in g.blocks:
                external.add((a, ac, b, bc) if a in g.blocks else (b, bc, a, ac))
        gb = g.blocks
        actual = {tuple(sorted(((gb[a], ac), (gb[b], bc)))) for a, ac, b, bc in g.links}
        assert actual == internal and len(g.links) == len(internal)
        ext = {(gb[a], ac, b, bc) for a, ac, b, bc in g.external_links}
        assert ext == external


def test_anchor_library_keeps_identical_block_numbers_in_different_poses(
    backend, monkeypatch
):
    arr = backend.array
    topo = _NS(
        block_types=[_NS(torsion_to_uaids={"chi1": _uaids(0)})],
        movable_axes={frozenset((1, 2)): 2},
    )
    monkeypatch.setattr(ConjugatedChiSamplerBase, "_group_topology", lambda *_: topo)

    class Library:
        def sample_chi_for_poses(self, pose, lib_task):
            # An observer must never see the caller's task temporarily changed.
            _eq(to_numpy(allowed), orig_allowed, strict=True)
            got = to_numpy(lib_task.per_block_conformer_sampler_allowed[:, :, 0])
            _eq(got, [[True, False], [True, False]])
            return None, arr([0, 1]), arr([[2], [3]]), arr([[0.25], [1.25]], np.float32)

    lib = Library()
    allowed = arr([[[False], [True]], [[False], [True]]])
    orig_allowed = to_numpy(allowed).copy()
    task = _NS(
        conformer_sampler_index={id(lib): 0},
        per_block_conformer_sampler_allowed=allowed,
        cons_bt_pose=arr([0, 1]),
        cons_bt_block=arr([0, 0]),
        cons_bt_block_type=arr([0, 1]),
    )
    pose = _NS(block_type_ind=arr([[0, 2], [1, 2]]))
    res = ConjugatedChiSamplerBase(library_sampler=lib).anchor_library_chi(
        pose, task, [_group(0), _group(1)]
    )
    assert set(res) == {(0, 0), (1, 0)}
    _eq(res[(0, 0)][1], [[0.25]])
    _eq(res[(1, 0)][1], [[1.25]])
    _eq(to_numpy(allowed), orig_allowed, strict=True)


def test_constrained_library_projection_preserves_first_distinct_states(
    backend, monkeypatch
):
    uaids = {"chi1": _uaids(0), "chi2": _uaids(1)}
    anchor = _NS(chi_samples=(), torsion_to_uaids=uaids)
    child = _NS(chi_samples=())
    pose = _NS(
        packed_block_types=_NS(active_block_types=[anchor, child]),
        block_type_ind=backend.array([[0, 1]]),
    )
    group = _group()
    topo = GroupSamplingTopology(
        [anchor, child],
        np.array([0, 5, 6]),
        {},
        _NS(bfto_2_orig=np.arange(6), preds=np.arange(6) - 1),
        {frozenset((1, 2)): 2},
    )
    monkeypatch.setattr(
        ConjugatedChiSamplerBase, "_find_groups", lambda self, pose: [group]
    )
    monkeypatch.setattr(ConjugatedChiSamplerBase, "_group_topology", lambda *_: topo)
    angles = np.array([[2.0, 1.0], [1.0, 1.0], [2.0, 2.0], [1.0, 2.0]])
    lib = {(0, 0): (np.tile([2, 3], (4, 1)), angles)}
    sampler = ConjugatedChiSamplerBase(library_sampler=object(), include_current=False)
    _, cols, confs = sampler.group_conformers(pose, lib, (4, 4))[0]
    assert cols == [(0, "chi1", 1, 2)]
    _eq(confs, [[2.0], [1.0]])
    with pytest.raises(ValueError, match="required 2 library states"):
        sampler.group_conformers(pose, lib, (2, 2))


def test_lockstep_rejects_mismatched_counts_before_native_scoring(backend):
    rots = _NS(n_rots_for_block=backend.array([[3, 2]]), correlated_groups=(_group(),))
    with pytest.raises(ValueError, match="differing rotamer counts"):
        _lockstep_group_for_block(None, rots)
    rots.n_rots_for_block = backend.array([[3, 3]])
    _assert_lockstep(None, rots, backend, np.zeros((1, 2), np.int32))


@pytest.mark.parametrize("counts", [[[3, 3]], [[3, 2]]])
def test_independent_samples_on_connected_blocks_are_not_correlated(backend, counts):
    pose, _ = _pose_graph(2, [(0, 1)], [], {0}, backend)
    assert _find_conjugated_groups(pose)
    rots = _NS(n_rots_for_block=backend.array(counts * 2))
    _assert_lockstep(pose, rots, backend, np.full((2, 2), -1, np.int32))


@pytest.mark.parametrize(
    "pose,blocks", [(-1, (0, 1)), (1, (0, 1)), (0, (-1, 0)), (0, (0, 2)), (0, (0, 0))]
)
def test_explicit_correlation_rejects_invalid_members(backend, pose, blocks):
    counts = backend.array(np.ones((1, 2), np.int64))
    with pytest.raises(ValueError, match="Invalid correlated block"):
        _correlation_indices(counts, (CorrelatedBlockGroup(pose, blocks),))


def test_single_state_groups_cannot_overlap(backend):
    counts = backend.array(np.ones((1, 3), np.int64))
    groups = (CorrelatedBlockGroup(0, (0, 1)), CorrelatedBlockGroup(0, (1, 2)))
    with pytest.raises(ValueError, match="multiple correlated groups"):
        _correlation_indices(counts, groups)


@pytest.mark.parametrize("extra_counts", [[1, 1], [0, 1]])
def test_late_independent_sampler_cannot_extend_correlated_members(
    backend, extra_counts
):
    task = _NS(cons_bt_pose=_i32(backend, [0, 0]), cons_bt_block=_i32(backend, [0, 1]))
    c0, c1 = _i32(backend, [3, 3]), _i32(backend, [0, 0, 0, 1, 1, 1])
    corr = (c0, c1, {"correlated_gbts": ((0, 1),)})
    extra = (_i32(backend, extra_counts), _i32(backend, []), {})
    with pytest.raises(ValueError, match="Independent or overlapping samplers"):
        correlated_groups_from_sample_dicts(task, [corr, extra])
    groups = correlated_groups_from_sample_dicts(task, [corr])
    assert [(g.pose, g.blocks) for g in groups] == [(0, (0, 1))]


def test_kinforest_cache_is_scoped_to_packed_block_types(monkeypatch, backend, device):
    calls, patch = [], monkeypatch.setattr

    def construct(types, links, anchor=0, kinforest_data=None):
        calls.append(links)
        return object(), object()

    if backend.framework == "torch":
        from tmol.pack.rotamer import _samplers as ops

        def topo(pbt, group, types):
            return _NS(
                block_types=pbt.active_block_types, kinforest=object(), offsets=object()
            )

        patch(ops, "_construct_block_group_kinforest", construct)
        patch(ops, "cached_group_sampling_topology", topo)
        lookup = ops.ConjugatedChiSampler()._group_kinforest
        cache_name = "conjugated_kinforest_cache"
    else:
        from functools import partial
        from tmol_jax.pack import samplers as ops

        patch(ops, "prepare_block_group_kinematics", construct)
        patch(ops, "_group_geom", lambda *_: object())
        lookup = partial(ops.ConjugatedChiSampler()._group_geometry, count=1)
        cache_name = "_group_geometry"

    group = _group()
    poses = [
        _NS(
            packed_block_types=_NS(active_block_types=[object(), object()]),
            block_type_ind=backend.array([[0, 1]]),
            device=device,
        )
        for _ in range(2)
    ]
    first = lookup(poses[0], group)
    assert lookup(poses[0], group) is first and lookup(poses[1], group) is not first
    assert len(calls) == 2
    for conn in range(33):
        lookup(poses[0], _group(conn=conn))
    assert len(getattr(poses[0].packed_block_types, cache_name)) == 32
    assert lookup(poses[0], group) is not first


def test_group_collapse_accepts_exclusive_end_offset(backend, device):
    rots = _NS(
        device=device,
        coords=backend.array(np.zeros((4, 3), np.float32)),
        correlated_groups=[_group()],
        block_ind_for_rot=_i32(backend, [0, 0, 1, 1]),
        n_rots_for_block=_i32(backend, [[2, 2, 0]]),
        rot_offset_for_block=_i32(backend, [[0, 2, 4]]),
        rot_offset_for_pose=_i32(backend, [0]),
        n_rots_for_pose=_i32(backend, [4]),
        pose_for_rot=_i32(backend, [0, 0, 0, 0]),
        block_type_ind_for_rot=_i32(backend, [0, 0, 1, 1]),
    )
    if backend.framework == "torch":
        from tmol.pack.rotamer._samplers import _collapse_group_rotamers

        c, _, _ = _collapse_group_rotamers(None, rots, rots.correlated_groups)
        attrs = ("rot_offset_for_block", "n_rots_for_block", "n_rots_for_pose")
        actuals = tuple(getattr(c, "compact_" + k) for k in attrs)
    else:
        from tmol_jax.pack.graph import _collapse_for_graph

        zeros = _i32(backend, [[0], [0], [0]])
        layout, *_ = _collapse_for_graph(rots, rots.coords[:1, 0], zeros)
        totals, _, counts, offsets, *_ = layout
        actuals = (offsets, counts, totals)
    for act, exp in zip(actuals, ([[0, 2, 3]], [[2, 1, 0]], [3])):
        backend.assert_close(act, _i32(backend, exp))
