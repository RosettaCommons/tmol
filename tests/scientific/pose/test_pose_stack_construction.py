"""Ragged pose construction, metadata transfer and connection distances."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import DATA
from tmol_core.chemical.constants import MAX_SIG_BOND_SEPARATION as CAP
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.pose.builder import _assert_connections_are_well_formed
from tmol_core.runtime import get_runtime, to_numpy
from tests.scientific.score import single_term


def _pose(api, pdb, device, end):
    return api.pose_stack_from_file(
        pdb,
        device=device,
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


@pytest.mark.parametrize("target_on_cpu", [False, True])
def test_concatenate_pose_stacks_moves_metadata(
    ubq_pdb, api, default_database, device, target_on_cpu
):
    runtime = get_runtime()
    cpu = runtime.resolve_device("cpu")
    target = cpu if target_on_cpu else device
    (term,) = single_term(api, default_database, device, "constraint").all_terms()
    inputs = []
    for source, end in [(device, 3), (cpu, 2)]:
        pose = _pose(api, ubq_pdb, source, end)
        atoms = np.array([[[0, 0, 0], [0, 1, 0]]], dtype=np.int32)
        params = np.array([[1.5, 0.1]], dtype=np.float32)
        constraints = api.ConstraintSet.create_empty(
            n_poses=1, device=source
        ).add_constraints(
            term.harmonic,
            runtime.from_numpy(atoms, device=source),
            runtime.from_numpy(params, device=source),
        )
        inputs.append(pose.replace(constraint_set=constraints))

    combined = api.PoseStackBuilder.from_poses(inputs, device=target)
    assert combined.device == target
    assert combined.packed_block_types.device == target
    assert combined.packed_block_types.n_atoms.device == target
    assert combined.constraint_set.device == target
    assert combined.constraint_set.constraint_atoms.device == target
    for index, pose in enumerate(inputs):
        np.testing.assert_array_equal(
            to_numpy(combined.coords[index, : pose.coords.shape[1]]),
            to_numpy(pose.coords[0]),
        )
        expected = to_numpy(pose.constraint_set.constraint_atoms[:, :2]).copy()
        expected[:, :, 0] = index
        np.testing.assert_array_equal(
            to_numpy(combined.constraint_set.constraint_atoms[index : index + 1, :2]),
            expected,
        )
        np.testing.assert_array_equal(
            to_numpy(combined.constraint_set.constraint_params[index : index + 1]),
            to_numpy(pose.constraint_set.constraint_params),
        )
        assert pose.constraint_set.device == pose.device
        assert pose.packed_block_types.device == pose.device


def test_concatenate_pose_stacks_ctor(ubq_pdb, api, device):
    poses = api.PoseStackBuilder.from_poses(
        [_pose(api, ubq_pdb, device, end) for end in (40, 60)],
        device=get_runtime().device_kind(device),
    )
    assert poses.block_type_ind.shape == (2, 60)
    assert poses.coords.shape == (2, 962, 3)
    max_n_conn = poses.packed_block_types.max_n_conn
    assert poses.inter_block_bondsep.shape == (2, 60, 60, max_n_conn, max_n_conn)
    assert poses.device == device
    assert poses.block_ind_for_rot.device == device
    np.testing.assert_array_equal(
        to_numpy(poses.block_ind_for_rot),
        np.tile(np.arange(60, dtype=np.int32), 2),
        strict=True,
    )


def test_create_pose_from_sequence(api, pbt):
    seqs = [list(seq) for seq in ("APLF", "FPD", "ASF")]
    pose = api.PoseStackBuilder.from_block_type_names(
        pbt, seqs, [[len(seq)] for seq in seqs]
    )
    np.testing.assert_array_equal(
        (to_numpy(pose.block_type_ind) >= 0).sum(axis=1), [4, 3, 3]
    )


def _check_connections(backend, connections):
    blocks = np.zeros(connections.shape[:2], dtype=np.int64)
    _assert_connections_are_well_formed(
        backend.array(blocks), backend.array(connections)
    )


def test_assert_connections_are_well_formed_batched(backend):
    connections = np.full((16, 3, 2, 2), -1, dtype=np.int64)
    connections[:, 0, 0] = [1, 1]
    connections[:, 1, 1] = [0, 0]
    _check_connections(backend, connections)


def test_assert_connections_are_well_formed_reports_malformed(backend):
    connections = np.full((1, 3, 2, 2), -1, dtype=np.int64)
    connections[0, 0, 0] = [1, 1]
    connections[0, 1, 1] = [2, 0]
    with pytest.raises(RuntimeError, match=r"malformed.*\[0, 1, 1, 2, 0\]"):
        _check_connections(backend, connections)


def test_assert_connections_are_well_formed_reports_out_of_range(backend):
    connections = np.full((1, 3, 2, 2), -1, dtype=np.int64)
    connections[0, 0, 0] = [3, 0]
    with pytest.raises(RuntimeError, match=r"malformed.*\[0, 0, 0, 3, 0\]"):
        _check_connections(backend, connections)


def test_blocks_without_connections_are_all_the_cap_apart(backend):
    counts = backend.array(np.zeros((2, 3), dtype=np.int32))
    intra = backend.array(np.full((2, 3, 3, 3), CAP, dtype=np.int32))
    connections = backend.array(np.full((2, 3, 3, 2), -1, dtype=np.int64))
    result = InterBlockBondsep.from_bonded_graph(counts, intra, connections)
    assert result.shape == (2, 3, 3, 3, 3)
    assert np.all(to_numpy(result.to_dense()) == CAP)


def _check_extra_connections(api, pbt, first, expected):
    # Single-residue chains isolate the extra links from the polymer bonds.
    sequences = [first, ["ALA", "CYD--dslf-a", "ALA", "CYD--dslf-a"]]
    pose = api.PoseStackBuilder.from_block_type_names(
        pbt, sequences, [[1] * len(row) for row in sequences]
    )
    gold = np.full((2, len(first), pbt.max_n_conn, 2), -1, np.int32)
    for i, pairs in enumerate([expected, [(1, 3)]]):
        for left, right in pairs:
            gold[i, left, 2] = [right, 2]
            gold[i, right, 2] = [left, 2]
    np.testing.assert_array_equal(
        to_numpy(pose.inter_residue_connections), gold, strict=True
    )


def test_incorporate_extra_connections_into_inter_res_conn_set(api, pbt):
    _check_extra_connections(
        api, pbt, ["ALA", "ALA", "CYD--dslf-a", "ALA", "CYD--dslf-a"], [(2, 4)]
    )


def test_incorporate_extra_connections_into_inter_res_conn_set2(api, pbt):
    _check_extra_connections(
        api,
        pbt,
        ["ALA", "CYD--dslf-b", "CYD--dslf-a", "ALA", "CYD--dslf-a", "CYD--dslf-b"],
        [(2, 4), (1, 5)],
    )


def test_construct_pose_stack_containing_disulfides_smoke(api, pbt):
    sequences = [
        ["ALA", "PRO", "CYD--dslf-first", "LEU", "CYD--dslf-first", "PHE"],
        ["PHE", "CYD--dslf-foo", "PRO", "CYD--dslf-foo", "ASP"],
    ]
    pose = api.PoseStackBuilder.from_block_type_names(
        pbt, sequences, [[len(seq)] for seq in sequences]
    )
    connections = to_numpy(pose.inter_residue_connections)
    np.testing.assert_array_equal(connections[0, 2, 2], [4, 2])
    np.testing.assert_array_equal(connections[1, 1, 2], [3, 2])


def _shortest_paths(distances):
    """Floyd-Warshall on the small dense reference graph, capped at CAP."""
    for k in range(len(distances)):
        np.minimum(distances, distances[:, k, None] + distances[k], out=distances)


def _distances(lengths, bridge):
    """Independent shortest paths between down, up and disulfide ports."""
    n = sum(lengths)
    paths = np.full((n, 3, n, 3), CAP, np.int8)
    for i in range(n):
        paths[i, :2, i, :2] = [[0, 2], [2, 0]]
        if i in bridge:
            paths[i, 2, i, :] = paths[i, :, i, 2] = [3, 3, 0]
    boundaries = np.cumsum(lengths)
    for i in range(1, n):
        if i not in boundaries:
            paths[i - 1, 1, i, 0] = paths[i, 0, i - 1, 1] = 1
    left, right = bridge
    paths[left, 2, right, 2] = paths[right, 2, left, 2] = 1
    _shortest_paths(paths.reshape(3 * n, 3 * n))
    return paths.transpose(0, 2, 1, 3)


def test_from_block_type_names_smoke(api, pbt):
    sequences = [
        ["ALA", "PRO", "CYD--dslf-first", "LEU", "CYD--dslf-first", "PHE"],
        ["PHE", "GLY", "SER", "CYD--dslf-foo", "PRO", "CYD--dslf-foo", "ASP", "GLY"],
    ]
    chain_lengths = [[2, 4], [3, 3, 2]]
    pose = api.PoseStackBuilder.from_block_type_names(pbt, sequences, chain_lengths)
    gold = np.full((2, 8, 8, pbt.max_n_conn, pbt.max_n_conn), CAP, np.int8)
    gold[0, :6, :6, :3, :3] = _distances(chain_lengths[0], (2, 4))
    gold[1, :, :, :3, :3] = _distances(chain_lengths[1], (3, 5))
    np.testing.assert_array_equal(
        to_numpy(pose.inter_block_bondsep.to_dense()), gold, strict=True
    )


def _heavy_pose_stack(api, array, device):
    array = array[np.char.upper(array.element.astype(str)) != "H"]
    context = api.io.build_context_from_atom_array(array, device=device)
    return api.pose_stack_from_atom_array(
        array, device=device, context=context, optimize_hydrogens=False
    )


def _oex_site_5xnl(api, device):
    """5XNL's Mn4CaO5 cluster (OEX A 401, 12 connections) and residues within 3 A."""
    path = DATA / "atomworks_regressions" / "decreasing_water_author_ids_5xnl.cif.zst"
    array = api.atom_array_from_file(path)
    cluster = array.coord[(array.res_name == "OEX") & (array.chain_id == "A")]
    distance = np.linalg.norm(array.coord[:, None] - cluster[None], axis=-1)
    residue = struc.get_all_residue_positions(array)
    return _heavy_pose_stack(
        api, array[np.isin(residue, residue[distance.min(axis=1) < 3.0])], device
    )


def _dense_bondsep(pose_stack):
    """Capped separations between every pair of connection sites."""
    pbt = pose_stack.packed_block_types
    types = to_numpy(pose_stack.block_type_ind)
    n_poses, n_blocks = types.shape
    dense = np.full(
        (n_poses, n_blocks, n_blocks, pbt.max_n_conn, pbt.max_n_conn), CAP, np.int8
    )
    partners = to_numpy(pose_stack.inter_residue_connections)
    for pose, block_types in enumerate(types):
        bts = {
            b: pbt.active_block_types[t] for b, t in enumerate(block_types) if t >= 0
        }
        nodes = [(b, c) for b, bt in bts.items() for c in range(len(bt.connections))]
        index = {node: i for i, node in enumerate(nodes)}
        dist = np.full((len(nodes), len(nodes)), CAP, np.int8)
        for i, (block, conn) in enumerate(nodes):
            atoms = bts[block].ordered_connection_atoms
            for other, atom in enumerate(atoms):
                sep = bts[block].path_distance[atoms[conn], atom]
                dist[i, index[block, other]] = min(int(sep), CAP)
            partner = partners[pose, block, conn]
            if partner[0] >= 0:
                dist[i, index[tuple(partner)]] = 1
        _shortest_paths(dist)
        block, conn = np.array(nodes, np.int64).reshape(-1, 2).T
        dense[pose, block[:, None], block, conn[:, None], conn] = dist
    return dense


@pytest.mark.parametrize(
    "structure",
    [
        "ubq_and_pertuzumab_stack",
        "oex_5xnl",
        "clf_nitrogenase_7adr",
        "sf4_ferredoxin_1fdn",
        "zn_tetrahedral_3ks3",
        "nco_zdna_1dn8",
        "heme_myoglobin_5yce",
    ],
)
def test_the_sparse_table_holds_every_short_path_and_only_near_blocks(
    structure, ubq_pdb, pertuzumab_pdb, api, device
):
    if structure == "ubq_and_pertuzumab_stack":
        pose = api.PoseStackBuilder.from_poses(
            [_pose(api, ubq_pdb, device, 9), _pose(api, pertuzumab_pdb, device, 100)],
            device=device,
        )
    elif structure == "oex_5xnl":
        pose = _oex_site_5xnl(api, device)
    else:
        path = DATA / "metal_fixtures" / f"{structure}.cif.zst"
        pose = _heavy_pose_stack(api, api.atom_array_from_file(path), device)
    ibb = pose.inter_block_bondsep
    dense = _dense_bondsep(pose)
    np.testing.assert_array_equal(to_numpy(ibb.to_dense()), dense, strict=True)
    near_blocks, bondsep = to_numpy(ibb.near_blocks), to_numpy(ibb.bondsep)
    assert bondsep.dtype == np.int8
    stored = near_blocks[..., 0] >= 0
    assert (stored[..., :-1] | ~stored[..., 1:]).all() and not stored[..., -1].any()
    assert (bondsep[~stored] == CAP).all() and (near_blocks[~stored][:, 1] == CAP).all()
    slab_min = bondsep.min(axis=(3, 4)).astype(np.int32)
    np.testing.assert_array_equal(near_blocks[..., 1], slab_min, strict=True)
    near = dense.min(axis=(3, 4)) < CAP
    assert ibb.n_slots == int(near.sum(axis=2).max()) + 1
