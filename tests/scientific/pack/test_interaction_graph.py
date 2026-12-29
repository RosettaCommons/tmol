"""Native complete and streaming interaction graphs on identical sparse inputs."""

from contextlib import contextmanager
import itertools

import numpy as np
import pytest

from tests.data import ubiquitin_interaction_graph
from tmol_core.pack.annealing import MIN_CPU_FUNNEL_THREADS
from tmol_core.pack.correlation import interaction_graph_inputs
from tmol_core.runtime import get_runtime, to_numpy

from . import (
    graph_execution,
    graph_metadata,
    packing_driver,
    score_entries,
    sparse_annealer_cases,
    sparse_annealer_graph,
    staged_graph,
)


def _complete(backend, layout, indices, values, width, *, bump=False, unique=False):
    if backend.framework == "torch":
        from tmol.pack.compiled._compiled import _build_interaction_graph

        return _build_interaction_graph(
            bump,
            width,
            layout,
            indices,
            values,
            n_unique=0 if bump and not unique else -1,
        )
    from tmol_jax._dlpack import dlpack_build_ig

    return (
        None,
        *dlpack_build_ig((*layout, indices, values), bump_check=bump, chunk_size=width),
    )


def _host(array):
    if array is None:
        return None
    data = to_numpy(array)
    if data.dtype == np.uint8:
        from tmol_jax._ffi import read_i64

        return read_i64(data)
    return data


def _coalesce(backend, indices, values, shape):
    if backend.framework == "torch":
        torch = backend.module
        coo = torch.sparse_coo_tensor(
            indices.to(torch.int64), values, size=shape
        ).coalesce()
        return coo.indices().to(torch.int32), coo.values()
    keys, inverse = np.unique(to_numpy(indices).T, axis=0, return_inverse=True)
    total = np.zeros(len(keys), np.float32)
    np.add.at(total, inverse.ravel(), to_numpy(values))
    return backend.array(keys.T.copy()), backend.array(total)


def _remaining_blocks(graph):
    fixed = _host(graph[7])
    remaining = np.count_nonzero(fixed == -1, axis=1)
    np.testing.assert_array_equal(remaining, remaining[0])
    np.testing.assert_array_equal(_host(graph[1]), remaining)
    return int(remaining[0])


def _dense_pair_offsets(backend, graph, batch, remaining):
    rows, neighbors, starts = graph[11:14]
    row = np.repeat(np.arange(batch * remaining), np.diff(_host(rows)))
    runtime = get_runtime()
    with backend.double_precision():
        dense = runtime.full(
            (batch * remaining, remaining),
            -1,
            dtype=backend.xp.int64,
            device=backend.device,
        )
        dense = runtime.scatter_set(
            dense, (backend.array(row), neighbors), backend.array(_host(starts))
        )
        return dense.reshape(batch, remaining, remaining)


def _finalists(backend):
    if backend.requested_device != "cuda":
        threads = (
            backend.module.get_num_threads()
            if backend.framework == "torch"
            else packing_driver(backend)._cpu_thread_budget()
        )
        if threads < MIN_CPU_FUNNEL_THREADS:
            return 1
    return 80


@contextmanager
def _torch_rng(backend, seed):
    torch = backend.module
    cuda = backend.requested_device == "cuda"
    with torch.random.fork_rng(devices=[backend.device] if cuda else []):
        if cuda:
            torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        yield


def _jax_annealer(backend, tables, width, maximum, seed, trials):
    driver = packing_driver(backend)
    options = dict(chunk_size=width, n_trajectories=trials)
    if backend.requested_device == "cuda":
        options.update(
            phase_seeds=backend.array(driver.cuda_phase_seeds(seed, 0)),
            max_rotamers=maximum,
        )
        return lambda: driver.anneal_cuda(*tables, **options)
    return lambda: driver.anneal_cpu(*tables, seed=seed, **options)


def _anneal_graph(backend, graph, width, seed):
    if backend.framework == "torch":
        from tmol.pack.compiled._compiled import _annealing_inputs, _bridge

        maximum, tables = _annealing_inputs(graph)
        with _torch_rng(backend, seed):
            return _bridge.pack_anneal(maximum, width, 128, tables)
    tables = (*graph[1:7], *graph[11:15], graph[10], graph[15])
    maximum = int(_host(graph[2]).max()) if backend.requested_device == "cuda" else 0
    return _jax_annealer(backend, tables, width, maximum, seed, 128)()


def _ubiquitin_entries(backend, api, pose, batch):
    one, two = ubiquitin_interaction_graph()
    counts = [len(one[str(i + 1)]) for i in range(len(one))]
    if batch > 1:
        pose = api.PoseStackBuilder.from_poses([pose] * batch, device=backend.device)
    totals, starts, sizes, offsets, owners, blocks = graph_metadata(
        [counts] * batch, backend.device
    )
    types = (
        pose.block_type_ind64 if backend.framework == "torch" else pose.block_type_ind
    )
    rotamers = api.pack.RotamerSet(
        n_rots_for_pose=totals,
        rot_offset_for_pose=starts,
        n_rots_for_block=sizes,
        rot_offset_for_block=offsets,
        pose_for_rot=owners,
        block_type_ind_for_rot=types[owners, blocks],
        block_ind_for_rot=blocks,
        coord_offset_for_rot=backend.array(np.zeros(len(blocks), np.int32)),
        coords=backend.array(np.zeros((pose.max_n_block_atoms, 3), np.float32)),
    )
    entries, energies = [], []
    for p, row in enumerate(to_numpy(offsets)):
        for i, j in itertools.combinations(range(len(row)), 2):
            table = two.get(f"{i + 1}-{j + 1}")
            if table is not None:
                a, b = np.indices(table.shape, dtype=np.int32).reshape(2, -1)
                entries.append((np.full_like(a, p), row[i] + a, row[j] + b))
                energies.append(table.ravel())
    return (
        rotamers,
        backend.array(np.concatenate(entries, axis=1), np.int32),
        backend.array(np.concatenate(energies), np.float32),
    )


def _annealer_tables(counts, width, *, independent=False):
    n = len(counts)
    blocks = np.repeat(np.arange(n, dtype=np.int32), counts)
    offsets = np.cumsum([0, *counts[:-1]], dtype=np.int32)
    local = np.arange(len(blocks)) - offsets[blocks]
    one_body = np.where(local == 0, 5, 15) if independent else local
    rows = [0] * (n + 1)
    neighbors, starts, chunks, pairs = [], [], [], []
    for a in range(n):
        if not independent:
            for b in (a - 1, a + 1):
                if 0 <= b < n:
                    neighbors.append(b)
                    starts.append(len(chunks))
                    for i in range(0, counts[a], width):
                        for j in range(0, counts[b], width):
                            chunks.append(len(pairs))
                            x = np.arange(i, min(i + width, counts[a]))
                            y = np.arange(j, min(j + width, counts[b]))
                            pairs.extend(np.add.outer(x, y).ravel())
        rows.append(len(neighbors))
    return (
        np.array([0, n], np.int32),
        np.array([0, len(blocks)], np.int32),
        np.zeros(2, np.int32),
        np.array([[0] * n, counts], np.int32),
        np.stack((np.zeros_like(offsets), offsets)),
        blocks,
        np.asarray(rows, np.int64),
        np.asarray(neighbors, np.int32),
        np.asarray(starts, np.int64),
        np.asarray(chunks, np.int64),
        np.asarray(one_body, np.float32),
        np.asarray(pairs, np.float32),
    )


def _annealer(backend, counts, width, seed, *, independent=False):
    tables = _annealer_tables(counts, width, independent=independent)
    cuda = backend.requested_device == "cuda"
    trials = 16 if independent else 128
    if backend.framework == "torch":
        from tmol.pack.compiled._compiled import _bridge

        torch = backend.module
        args = tuple(map(backend.array, tables))
        rng = torch.cuda if cuda else torch

        def run():
            with _torch_rng(backend, seed):
                s, a = _bridge.pack_anneal(sum(counts), width, trials, args)
                return s, a, rng.get_rng_state()

    else:
        from tmol_jax._ffi import encode_i64

        args = tuple(
            backend.array(encode_i64(a) if a.dtype == np.int64 else a) for a in tables
        )
        run = _jax_annealer(backend, args, width, sum(counts), seed, trials)

    return lambda: tuple(to_numpy(a).copy() for a in run())


@pytest.mark.parametrize(
    "counts,expected_counts,expected_offsets",
    [
        ([[2, 3, 0], [0, 0, 0]], [5, 0], [0, 5]),
        ([[0, 0, 0], [2, 3, 0]], [0, 5], [0, 0]),
        ([[2, 3, 0], [0, 0, 0], [2, 0, 0]], [5, 0, 2], [0, 5, 5]),
        ([[0, 0, 0], [0, 0, 0]], [0, 0], [0, 0]),
        ([[], []], [0, 0], [0, 0]),
        ([[2, 1, 0], [0, 0, 0]], [2, 0], [0, 2]),
    ],
    ids=[
        "trailing",
        "leading",
        "interior",
        "all_empty",
        "zero_columns",
        "retained_subset",
    ],
)
def test_interaction_graph_empty_pose_offsets(
    backend, device, counts, expected_counts, expected_offsets
):
    graph = _complete(
        backend,
        graph_metadata(counts, device),
        backend.array(np.empty((3, 0), np.int32)),
        backend.array([], np.float32),
        32,
    )
    if backend.framework == "torch":
        assert graph[0].item() == max(expected_counts)
    np.testing.assert_array_equal(_host(graph[2]), expected_counts)
    np.testing.assert_array_equal(_host(graph[3]), expected_offsets)


def test_bump_pruning_accepts_both_pair_directions(backend, device):
    # Partial chunks on both ends, a duplicate, and one pruned rotamer.
    layout = graph_metadata([[5, 3, 1]], device)
    indices, values = score_entries(layout, [(0, 0, 1), (0, 1, 2)])
    pairs = np.concatenate([to_numpy(indices), to_numpy(indices)[:, -1:]], axis=1)
    scores = np.append(to_numpy(values), to_numpy(values)[-1])
    scores[0] += 10

    def build():
        return tuple(
            map(
                _host,
                _complete(
                    backend,
                    layout,
                    backend.array(pairs.copy()),
                    backend.array(scores),
                    2,
                    bump=True,
                ),
            )
        )

    expected = build()
    assert 0 not in expected[8]
    pairs[1:, :-1] = pairs[[2, 1], :-1]
    for actual, ref in zip(build(), expected, strict=True):
        np.testing.assert_array_equal(actual, ref, strict=True)


def test_chunk_topology_scales_with_observed_block_edges(backend, device):
    """Two directed edges need just two words, including beyond block 128."""
    meta = graph_metadata([[65] * 129], device)
    idx, val = score_entries(meta, [(0, 0, 128)])
    execution = graph_execution(get_runtime())
    empty = backend.array([], np.float32)
    empty_idx = backend.array(np.empty((3, 0), np.int32))
    base = execution._build_interaction_graph(False, 32, meta, empty_idx, empty)
    adj, mapping = execution._initialize_interaction_graph_topology(
        meta[2], base[4], empty
    )
    (adj,) = execution._note_interaction_graph_topology(
        meta[-1], mapping, adj, idx, val
    )
    assert (
        to_numpy(
            execution._finalize_interaction_graph_topology(32, base[4], adj, empty)[4]
        ).size
        == 2
    )


def test_no_bump_graph_takes_more_blocks_than_a_block_pair_table_indexes(
    backend, device
):
    n_blocks = 46_341
    assert n_blocks * n_blocks > 2**31 - 1
    big_layout = graph_metadata(np.ones((1, n_blocks), np.int64), device)
    empty = backend.array([], np.float32)
    empty_idx = backend.array(np.empty((3, 0), np.int32))
    assert len(_complete(backend, big_layout, empty_idx, empty, 16)) == 16
    with pytest.raises((OverflowError, RuntimeError), match="block-pair dispatch"):
        _complete(backend, big_layout, empty_idx, empty, 16, bump=True)


@pytest.mark.parametrize(
    "counts,edges",
    [
        ([[3, 2, 1, 1]], [(0, 0, 1), (0, 0, 2), (0, 1, 3), (0, 2, 3)]),
        (
            [[2, 3, 2, 1]],
            [(0, a, b) for a in range(4) for b in range(a + 1, 4)],
        ),
        (
            [[2, 4, 1, 0], [3, 2, 0, 1]],
            [(0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 1, 3)],
        ),
        (
            [[3] * 130],
            [(0, 0, j) for j in (1, 31, 32, 63, 64, 95, 96, 127, 128, 129)],
        ),
        ([[2, 3, 1, 0]], []),
    ],
    ids=["sparse", "dense", "jagged", "word_boundaries", "empty"],
)
@pytest.mark.parametrize("duplicate", [False, True], ids=["unique", "duplicate"])
def test_streaming_graph_matches_existing(backend, device, counts, edges, duplicate):
    metadata = graph_metadata(counts, device)
    indices, values = score_entries(metadata, edges, duplicate=duplicate)
    split = indices.shape[1] // 2
    streamed = staged_graph(
        metadata,
        [(indices[:, :split], values[:split]), (indices[:, split:], values[split:])],
        chunk_size=2,
    )
    n = int(metadata[0].sum())
    existing = _complete(
        backend, metadata, *_coalesce(backend, indices, values, (len(counts), n, n)), 2
    )
    for idx, (actual, expected) in enumerate(zip(streamed, existing, strict=True)):
        if expected is None:
            assert actual is None
        else:
            tol = 1e-6 if idx in (9, 10, 15) else 0
            backend.assert_close(actual, expected, atol=tol, rtol=tol)

    offsets, neighbors = map(_host, streamed[11:13])
    width = streamed[4].shape[1]

    def row(pose, block):
        i = pose * width + block
        return neighbors[offsets[i] : offsets[i + 1]]

    for pose in range(len(counts)):
        for block in range(width):
            adj = row(pose, block)
            np.testing.assert_array_equal(adj, np.sort(adj))
            for neighbor in adj:
                assert block in row(pose, neighbor)


def test_recorded_rotamer_layout(backend, api, ubiquitin, device):
    index_dt = backend.xp.int64 if backend.framework == "torch" else backend.xp.int32
    for batch in (1, 2):
        rots, indices, values = _ubiquitin_entries(backend, api, ubiquitin(), batch)
        n = 1518 * batch
        for array, shape, dtype in (
            (rots.n_rots_for_pose, (batch,), index_dt),
            (rots.rot_offset_for_pose, (batch,), index_dt),
            (rots.n_rots_for_block, (batch, 76), index_dt),
            (rots.rot_offset_for_block, (batch, 76), index_dt),
            (rots.pose_for_rot, (n,), index_dt),
            (rots.block_type_ind_for_rot, (n,), index_dt),
            (rots.block_ind_for_rot, (n,), backend.xp.int32),
            (indices, (3, 304426 * batch), backend.xp.int32),
            (values, (304426 * batch,), backend.xp.float32),
        ):
            assert array.device == device
            assert array.shape == shape
            assert array.dtype == dtype


@pytest.mark.parametrize("batch", [1, 2])
def test_recorded_interaction_graph(backend, api, ubiquitin, device, batch):
    """Check every surviving sparse entry in both directions after bump pruning."""
    rots, indices, values = _ubiquitin_entries(backend, api, ubiquitin(), batch)
    width = 16
    layout = interaction_graph_inputs(rots)
    pruned = _complete(backend, layout, indices, values, width, bump=True, unique=True)
    remaining = _remaining_blocks(pruned)
    dense = _dense_pair_offsets(backend, pruned, batch, remaining)
    assert dense.shape == (batch, remaining, remaining)
    assert dense.dtype == backend.xp.int64 and dense.device == device
    assert all(a.device == device for a in pruned[11:])
    chunks, energies = map(_host, pruned[14:])
    assert chunks.shape == (3698 * batch,) and chunks.dtype == np.int64
    assert energies.shape == (423884 * batch,) and energies.dtype == np.float32

    counts, offsets, blocks, _, original = map(_host, pruned[4:9])
    retained = np.full(rots.n_rotamers_total, -1, np.int32)
    retained[original] = np.arange(len(original))
    pose, left, right = to_numpy(indices)
    a, b = retained[left], retained[right]
    keep = (a >= 0) & (b >= 0)
    pose, a, b, expected = pose[keep], a[keep], b[keep], to_numpy(values)[keep]
    np.testing.assert_array_equal(np.bincount(pose, minlength=batch), 211942)
    np.testing.assert_array_equal(
        np.bincount(pose[expected != 0], minlength=batch), 153259
    )
    pairs = to_numpy(dense)
    for first, second in ((a, b), (b, a)):
        i, j = blocks[first], blocks[second]
        pair = pairs[pose, i, j]
        x, u = divmod(first - offsets[pose, i], width)
        y, v = divmod(second - offsets[pose, j], width)
        cols = counts[pose, j]
        start = chunks[
            np.where(pair >= 0, pair + x * ((cols + width - 1) // width) + y, 0)
        ]
        present = (pair >= 0) & (start >= 0)
        np.testing.assert_array_equal(expected[~present], 0)
        pos = start + u * np.minimum(width, cols - y * width) + v
        np.testing.assert_array_equal(energies[pos[present]], expected[present])


@pytest.mark.parametrize("batch", [1, 2])
def test_recorded_annealing(backend, api, ubiquitin, device, batch):
    rots, indices, values = _ubiquitin_entries(backend, api, ubiquitin(), batch)
    width = 16
    unpruned = _complete(
        backend, interaction_graph_inputs(rots), indices, values, width
    )
    rem_unpruned = _remaining_blocks(unpruned)
    scores, assignments = _anneal_graph(backend, unpruned, width, 42)
    assert scores.device == assignments.device == device
    assert scores.shape == (batch, _finalists(backend))
    assert assignments.shape == (*scores.shape, rem_unpruned)
    s_np = to_numpy(scores)
    assert np.all(np.isfinite(s_np)) and np.all(np.diff(s_np, axis=1) >= 0)


@pytest.mark.parametrize("chunk_size", [7, 16, 32])
@sparse_annealer_cases
def test_sparse_annealing_minimum(backend, device, chunk_size, counts, edges):
    graph, expected = sparse_annealer_graph(counts, edges, device, chunk_size)
    scores, assignments = _anneal_graph(backend, graph, chunk_size, 20261006)
    assert scores.shape == (len(counts), _finalists(backend))
    assert assignments.shape == (*scores.shape, graph[4].shape[1])
    assert assignments.device == scores.device == device
    assert not np.count_nonzero(to_numpy(assignments))
    target = np.repeat(np.asarray(expected, np.float32)[:, None], scores.shape[1], 1)
    backend.assert_close(scores, backend.array(target))


def test_cuda_ranks_finalists_before_rounding(backend, device):
    if backend.requested_device != "cuda":
        pytest.skip("CUDA finalist ranking")
    graph = _complete(
        backend,
        graph_metadata([[2, 2, 2]], device),
        backend.array([[0] * 5, [0, 0, 1, 4, 5], [0, 3, 2, 4, 5]], np.int32),
        backend.array([1, 100, 100, 2**24, 2**24], np.float32),
        32,
    )
    scores, assignments = _anneal_graph(backend, graph, 32, 42)
    np.testing.assert_array_equal(to_numpy(scores), 2**24)
    choices = to_numpy(assignments)[0, :, 0]
    assert choices[0] == 1 and choices[-1] == 0 and np.all(np.diff(choices) <= 0)


@pytest.mark.parametrize("counts", ([0, 0], [2, 3]))
def test_annealer_determinism_and_empty_pose(backend, counts):
    run = _annealer(backend, counts, 2, 42, independent=True)
    scores, assignments, *_ = run()
    again, repeated, *_ = run()
    np.testing.assert_array_equal(scores, again)
    np.testing.assert_array_equal(assignments, repeated)
    np.testing.assert_array_equal(scores[0], 0.0)
    np.testing.assert_array_equal(assignments[0], 0)
    if backend.requested_device == "cuda" and not any(counts):
        np.testing.assert_array_equal(assignments[1], 0)
    np.testing.assert_allclose(scores[1], 5.0 * sum(c > 0 for c in counts), atol=1e-5)


@pytest.mark.parametrize(
    "chunk_size,n_res",
    [
        (7, 3),
        (16, 1),
        (16, 2),
        (16, 128),
        (16, 129),
        (32, 3),
        (32, 256),
        (32, 257),
        (32, 2048),
        (32, 2049),
    ],
)
def test_annealer_assignment_cache_boundaries(backend, chunk_size, n_res):
    counts = [35, 36, 17] if n_res == 3 else [1 if n_res <= 2 else 2] * n_res
    scores, assignments, *_ = _annealer(backend, counts, chunk_size, 20260911)()
    finalists = _finalists(backend)
    assert scores.shape == (2, finalists)
    assert assignments.shape == (2, finalists, n_res)
    assert not np.count_nonzero(scores) and not np.count_nonzero(assignments)


@pytest.mark.parametrize("n_res", [128, 129])
def test_annealer_fixed_seed_is_repeatedly_exact(backend, n_res):
    run = _annealer(backend, [2] * n_res, 16, 20260915)
    expected = run()
    for _ in range(2):
        for result, ref in zip(run(), expected, strict=True):
            np.testing.assert_array_equal(result, ref)


@pytest.mark.parametrize(
    "interacting_blocks",
    [[(0, 1), (2, 3)], [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]],
    ids=["sparse", "dense"],
)
def test_csr_interaction_graph_exact_reference(backend, device, interacting_blocks):
    n_blocks, rots_per_block = 4, 2
    sparse_indices, sparse_values, expected = [], [], {}
    for b1, b2 in interacting_blocks:
        for l1 in range(rots_per_block):
            for l2 in range(rots_per_block):
                val = float(100 * b1 + 10 * b2 + 2 * l1 + l2)
                sparse_indices.append(
                    (0, b1 * rots_per_block + l1, b2 * rots_per_block + l2)
                )
                sparse_values.append(val)
                expected[(b1, b2, l1, l2)] = val

    result = _complete(
        backend,
        graph_metadata([[rots_per_block] * n_blocks], device),
        backend.array(sparse_indices, np.int32).T,
        backend.array(sparse_values, np.float32),
        2,
    )
    counts, offsets = map(_host, result[4:6])
    rows, neighbors, pairs, chunks, values = map(_host, result[11:])
    assert neighbors.tolist() == [
        nb
        for b in range(n_blocks)
        for nb in range(n_blocks)
        if b != nb and (min(b, nb), max(b, nb)) in interacting_blocks
    ]
    dense = np.full((n_blocks, n_blocks), -1, np.int64)
    for b in range(n_blocks):
        sl = slice(rows[b], rows[b + 1])
        dense[b, neighbors[sl]] = pairs[sl]
    for (a, b, i, j), energy in expected.items():
        for first, second, x, y in ((a, b, i, j), (b, a, j, i)):
            pair = dense[first, second]
            assert pair >= 0 and offsets[0, first] == first * rots_per_block
            assert values[chunks[pair] + x * counts[0, second] + y] == energy
