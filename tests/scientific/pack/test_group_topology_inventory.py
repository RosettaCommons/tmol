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


def _pose_graph(n_blocks, conjugations, other_bonds, polymers, backend):
    edges = [(a, b, True) for a, b in conjugations] + [
        (a, b, False) for a, b in other_bonds
    ]
    degree = [0] * n_blocks
    ports = []
    for a, b, conjugated in edges:
        ac = degree[a]
        degree[a] += 1
        bc = degree[b]
        degree[b] += 1
        ports.append((a, ac, b, bc, conjugated))
    n_conn = [n + int(b in polymers) for b, n in enumerate(degree)]
    width = max(n_conn)
    connections = np.full((2, n_blocks, width, 2), -1, dtype=np.int32)
    conjugated = np.zeros((n_blocks, width), dtype=bool)
    for a, ac, b, bc, is_conjugated in ports:
        connections[:, a, ac] = b, bc
        connections[:, b, bc] = a, ac
        conjugated[a, ac] = conjugated[b, bc] = is_conjugated
    pbt = SimpleNamespace(
        active_block_types=[
            SimpleNamespace(
                properties=SimpleNamespace(
                    polymer=SimpleNamespace(is_polymer=b in polymers)
                )
            )
            for b in range(n_blocks)
        ],
        conjugation_conn=backend.array(conjugated),
        n_conn=backend.array(n_conn),
        up_conn_inds=backend.array(
            [degree[b] if b in polymers else -1 for b in range(n_blocks)]
        ),
        down_conn_inds=backend.array([-1] * n_blocks),
    )
    pose = SimpleNamespace(
        packed_block_types=pbt,
        n_poses=2,
        max_n_blocks=n_blocks,
        block_type_ind=backend.array([list(range(n_blocks))] * 2),
        inter_residue_connections=backend.array(connections),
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
    for pose_index, group in enumerate(groups):
        assert group.pose == pose_index
        internal, external = set(), set()
        for a, ac, b, bc, _ in ports:
            if a in group.blocks and b in group.blocks:
                internal.add(tuple(sorted(((a, ac), (b, bc)))))
            elif a in group.blocks:
                external.add((a, ac, b, bc))
            elif b in group.blocks:
                external.add((b, bc, a, ac))
        actual = {
            tuple(sorted(((group.blocks[a], ac), (group.blocks[b], bc))))
            for a, ac, b, bc in group.links
        }
        assert actual == internal
        assert len(group.links) == len(internal)
        assert {
            (group.blocks[a], ac, b, bc) for a, ac, b, bc in group.external_links
        } == external


def test_anchor_library_keeps_identical_block_numbers_in_different_poses(
    backend, monkeypatch
):
    monkeypatch.setattr(
        ConjugatedChiSamplerBase,
        "_group_topology",
        lambda *args: SimpleNamespace(
            block_types=[
                SimpleNamespace(
                    torsion_to_uaids={
                        "chi1": [(0, -1, -1), (1, -1, -1), (2, -1, -1), (3, -1, -1)]
                    }
                )
            ],
            movable_axes={frozenset((1, 2)): 2},
        ),
    )

    class Library:
        def sample_chi_for_poses(self, pose, library_task):
            # An observer must never see the caller's task temporarily changed.
            np.testing.assert_array_equal(
                to_numpy(allowed), original_allowed, strict=True
            )
            selected = library_task.per_block_conformer_sampler_allowed[:, :, 0]
            np.testing.assert_array_equal(
                to_numpy(selected), [[True, False], [True, False]]
            )
            return (
                None,
                backend.array([0, 1]),
                backend.array([[2], [3]]),
                backend.array([[0.25], [1.25]], np.float32),
            )

    library = Library()
    sampler = ConjugatedChiSamplerBase(library_sampler=library)
    allowed = backend.array([[[False], [True]], [[False], [True]]])
    original_allowed = to_numpy(allowed).copy()
    task = SimpleNamespace(
        conformer_sampler_index={id(library): 0},
        per_block_conformer_sampler_allowed=allowed,
        cons_bt_pose=backend.array([0, 1]),
        cons_bt_block=backend.array([0, 0]),
        cons_bt_block_type=backend.array([0, 1]),
    )
    pose = SimpleNamespace(block_type_ind=backend.array([[0, 2], [1, 2]]))
    groups = [ConjugatedGroup(p, (0, 1), ((0, 0, 1, 0),)) for p in range(2)]
    result = sampler.anchor_library_chi(pose, task, groups)
    assert set(result) == {(0, 0), (1, 0)}
    np.testing.assert_array_equal(result[(0, 0)][1], [[0.25]])
    np.testing.assert_array_equal(result[(1, 0)][1], [[1.25]])
    np.testing.assert_array_equal(to_numpy(allowed), original_allowed, strict=True)


def test_constrained_library_projection_preserves_first_distinct_states(
    backend, monkeypatch
):

    anchor = SimpleNamespace(
        chi_samples=(),
        torsion_to_uaids={
            "chi1": [(0, -1, -1), (1, -1, -1), (2, -1, -1), (3, -1, -1)],
            "chi2": [(1, -1, -1), (2, -1, -1), (3, -1, -1), (4, -1, -1)],
        },
    )
    child = SimpleNamespace(chi_samples=())
    pose = SimpleNamespace(
        packed_block_types=SimpleNamespace(active_block_types=[anchor, child]),
        block_type_ind=backend.array([[0, 1]]),
    )
    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    topology = GroupSamplingTopology(
        [anchor, child],
        np.array([0, 5, 6]),
        {},
        SimpleNamespace(bfto_2_orig=np.arange(6), preds=np.arange(6) - 1),
        {frozenset((1, 2)): 2},
    )
    monkeypatch.setattr(
        ConjugatedChiSamplerBase, "_find_groups", lambda self, pose: [group]
    )
    monkeypatch.setattr(
        ConjugatedChiSamplerBase, "_group_topology", lambda *args: topology
    )
    library = {
        (0, 0): (
            np.tile([2, 3], (4, 1)),
            np.array([[2.0, 1.0], [1.0, 1.0], [2.0, 2.0], [1.0, 2.0]]),
        )
    }
    sampler = ConjugatedChiSamplerBase(library_sampler=object(), include_current=False)
    _, columns, conformers = sampler.group_conformers(pose, library, (4, 4))[0]
    assert columns == [(0, "chi1", 1, 2)]
    np.testing.assert_array_equal(conformers, [[2.0], [1.0]])
    with pytest.raises(ValueError, match="required 2 library states"):
        sampler.group_conformers(pose, library, (2, 2))


def test_lockstep_rejects_mismatched_counts_before_native_scoring(backend):
    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    rotamers = SimpleNamespace(
        n_rots_for_block=backend.array([[3, 2]]),
        correlated_groups=(group,),
    )
    with pytest.raises(ValueError, match="differing rotamer counts"):
        _lockstep_group_for_block(None, rotamers)
    rotamers.n_rots_for_block = backend.array([[3, 3]])
    result = _lockstep_group_for_block(None, rotamers)
    assert result.device == backend.device
    np.testing.assert_array_equal(
        to_numpy(result), np.zeros((1, 2), np.int32), strict=True
    )


@pytest.mark.parametrize("counts", [[[3, 3]], [[3, 2]]])
def test_independent_samples_on_connected_blocks_are_not_correlated(backend, counts):
    pose, _ = _pose_graph(2, [(0, 1)], [], {0}, backend)
    assert _find_conjugated_groups(pose)
    rots = SimpleNamespace(n_rots_for_block=backend.array(counts * 2))
    actual = _lockstep_group_for_block(pose, rots)
    assert actual.device == backend.device
    np.testing.assert_array_equal(
        to_numpy(actual), np.full((2, 2), -1, np.int32), strict=True
    )


@pytest.mark.parametrize(
    "pose,blocks", [(-1, (0, 1)), (1, (0, 1)), (0, (-1, 0)), (0, (0, 2)), (0, (0, 0))]
)
def test_explicit_correlation_rejects_invalid_members(backend, pose, blocks):
    counts = backend.array(np.ones((1, 2), np.int64))
    with pytest.raises(ValueError, match="Invalid correlated block"):
        _correlation_indices(counts, (CorrelatedBlockGroup(pose, blocks),))


def test_single_state_groups_cannot_overlap(backend):
    counts = backend.array(np.ones((1, 3), np.int64))
    with pytest.raises(ValueError, match="multiple correlated groups"):
        _correlation_indices(
            counts, (CorrelatedBlockGroup(0, (0, 1)), CorrelatedBlockGroup(0, (1, 2)))
        )


@pytest.mark.parametrize("extra_counts", [[1, 1], [0, 1]])
def test_late_independent_sampler_cannot_extend_correlated_members(
    backend, extra_counts
):
    def tensor(x):
        return backend.array(x, np.int32)

    task = SimpleNamespace(cons_bt_pose=tensor([0, 0]), cons_bt_block=tensor([0, 1]))
    correlated = (
        tensor([3, 3]),
        tensor([0, 0, 0, 1, 1, 1]),
        {"correlated_gbts": ((0, 1),)},
    )
    extra = (tensor(extra_counts), tensor([]), {})
    with pytest.raises(ValueError, match="Independent or overlapping samplers"):
        correlated_groups_from_sample_dicts(task, [correlated, extra])
    groups = correlated_groups_from_sample_dicts(task, [correlated])
    assert [(g.pose, g.blocks) for g in groups] == [(0, (0, 1))]


def test_kinforest_cache_is_scoped_to_packed_block_types(monkeypatch, backend, device):
    calls = []

    def construct(types, links, anchor=0, kinforest_data=None):
        calls.append(links)
        return object(), object()

    if backend.framework == "torch":
        from tmol.pack.rotamer import _samplers as ops

        monkeypatch.setattr(ops, "_construct_block_group_kinforest", construct)
        monkeypatch.setattr(
            ops,
            "cached_group_sampling_topology",
            lambda pbt, group, types: SimpleNamespace(
                block_types=pbt.active_block_types, kinforest=object(), offsets=object()
            ),
        )
        lookup = ops.ConjugatedChiSampler()._group_kinforest
        cache_name = "conjugated_kinforest_cache"
    else:
        from tmol_jax.pack import samplers as ops
        from functools import partial

        monkeypatch.setattr(ops, "prepare_block_group_kinematics", construct)
        monkeypatch.setattr(ops, "_group_geom", lambda *args: object())
        lookup = partial(ops.ConjugatedChiSampler()._group_geometry, count=1)
        cache_name = "_group_geometry"

    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    poses = [
        SimpleNamespace(
            packed_block_types=SimpleNamespace(active_block_types=[object(), object()]),
            block_type_ind=backend.array([[0, 1]]),
            device=device,
        )
        for _ in range(2)
    ]
    first = lookup(poses[0], group)
    assert lookup(poses[0], group) is first
    assert lookup(poses[1], group) is not first
    assert len(calls) == 2
    for conn in range(33):
        lookup(poses[0], ConjugatedGroup(0, (0, 1), ((0, conn, 1, 0),)))
    assert len(getattr(poses[0].packed_block_types, cache_name)) == 32
    assert lookup(poses[0], group) is not first


def test_group_collapse_accepts_exclusive_end_offset(backend, device):
    def tensor(values):
        return backend.array(values, np.int32)

    rots = SimpleNamespace(
        device=device,
        coords=backend.array(np.zeros((4, 3), np.float32)),
        correlated_groups=[ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))],
        block_ind_for_rot=tensor([0, 0, 1, 1]),
        n_rots_for_block=tensor([[2, 2, 0]]),
        rot_offset_for_block=tensor([[0, 2, 4]]),
        rot_offset_for_pose=tensor([0]),
        n_rots_for_pose=tensor([4]),
        pose_for_rot=tensor([0, 0, 0, 0]),
        block_type_ind_for_rot=tensor([0, 0, 1, 1]),
    )
    if backend.framework == "torch":
        from tmol.pack.rotamer._conjugated_groups import _collapse_group_rotamers

        collapse, _, _ = _collapse_group_rotamers(None, rots, rots.correlated_groups)
        offsets = collapse.compact_rot_offset_for_block
        counts = collapse.compact_n_rots_for_block
        totals = collapse.compact_n_rots_for_pose
    else:
        from tmol_jax.pack.graph import _collapse_for_graph

        layout, *_ = _collapse_for_graph(
            rots, rots.coords[:1, 0], tensor([[0], [0], [0]])
        )
        totals, _, counts, offsets, *_ = layout
    backend.assert_close(offsets, tensor([[0, 2, 3]]))
    backend.assert_close(counts, tensor([[2, 1, 0]]))
    backend.assert_close(totals, tensor([3]))
