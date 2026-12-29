import pytest
import torch
from torch.testing import assert_close

from tests.scientific.pack import (
    graph_metadata,
    score_entries,
    sparse_annealer_cases,
    sparse_annealer_graph,
    staged_graph,
)
from tmol.pack._pack_rotamers import _build_streaming_interaction_graph
from tmol.pack.compiled._compiled import (
    _annealing_inputs,
    _bridge,
    _build_interaction_graph,
)
from tmol.tests import requires_cuda

_CUDA = torch.device("cuda")


def annealer_inputs(graph, chunk_size):
    maximum, arrays = _annealing_inputs(graph)
    return maximum, chunk_size, 128, arrays


def _eq(a, b):
    assert_close(a, b, rtol=0, atol=0)


def _entries_to_tensors(entries, device):
    p, i, j, v = zip(*entries)
    return (
        torch.tensor([p, i, j], dtype=torch.int32, device=device),
        torch.tensor(v, dtype=torch.float32, device=device),
    )


def _seeds(values, device):
    return torch.tensor(values, dtype=torch.int64, device=device)


def _padded_counts(active, n_poses):
    return [active] + [[0] * len(active) for _ in range(n_poses - 1)]


def _pair2(rot, start, val):
    return [(0, rot, start, val), (0, rot, start + 1, val)]


def _dup_pair2(rot, start, val):
    return [(0, rot, start, val)] * 2 + [(0, rot, start + 1, val)] * 2


def _scorer(fn):
    class _S:
        def _iter_weighted_sparse_entries(self, *args, **kwargs):
            return fn(*args, **kwargs)

    return _S()


def _assert_const(tensor, value):
    assert torch.equal(tensor, torch.full_like(tensor, value))


def _assert_sparse_opt(scores, assignments, expected):
    assert torch.count_nonzero(assignments).item() == 0
    assert torch.equal(scores, scores.new_tensor(expected)[:, None].expand_as(scores))


def _assert_graphs_equal(a, b, *, equal_nan=False, cross_device=False):
    for ta, tb in zip(a, b, strict=True):
        assert_close(
            ta, tb.cpu() if cross_device else tb, rtol=0, atol=0, equal_nan=equal_nan
        )


def _bump_check_devices():
    return [torch.device("cpu"), *([_CUDA] if torch.cuda.is_available() else [])]


def _check_bump_case(
    counts,
    entries,
    expected_fixed,
    expected_kept,
    *,
    expected_molten=None,
    expected_rots=None,
    equal_nan=False,
    check_block_invariant=False,
):
    graphs = []
    for device in _bump_check_devices():
        meta = graph_metadata(counts, device)
        graph = _build_interaction_graph(
            True, 2, meta, *_entries_to_tensors(entries, device)
        )
        if expected_molten is not None:
            assert graph[1].tolist() == expected_molten
        if expected_rots is not None:
            assert graph[2].tolist() == expected_rots
        assert (
            graph[7].tolist() == expected_fixed and graph[8].tolist() == expected_kept
        )
        if check_block_invariant:
            n_fixed = sum(1 for x in graph[7][0].tolist() if x != -1)
            assert int(graph[1][0].item()) + n_fixed == len(counts[0])
        graphs.append(graph)
    if len(graphs) == 2:
        _assert_graphs_equal(
            graphs[0], graphs[1], equal_nan=equal_nan, cross_device=True
        )


def _anneal_entries(
    counts, entries, device=_CUDA, *, chunk_size=32, n_trajectories=128, seeds=None
):
    meta = graph_metadata(counts, device)
    graph = _build_interaction_graph(
        False, chunk_size, meta, *_entries_to_tensors(entries, device)
    )
    maximum, arrays = _annealing_inputs(graph)
    if seeds is not None:
        inputs = [*arrays, _seeds(seeds, device)]
    else:
        torch.manual_seed(0)
        inputs = arrays
    return _bridge.pack_anneal(maximum, chunk_size, n_trajectories, inputs)


@requires_cuda
def test_streaming_graph_on_cuda_preserves_assignments_and_rng_advancement():
    counts = [[3, 2, 2, 1]]
    edges = [(0, i, j) for i in range(4) for j in range(i + 1, 4)]
    meta = graph_metadata(counts, _CUDA)
    indices, values = score_entries(meta, edges, duplicate=True)
    split = indices.shape[1] // 2
    streamed = staged_graph(
        meta,
        [(indices[:, :split], values[:split]), (indices[:, split:], values[split:])],
        chunk_size=2,
    )
    total = int(meta[0].sum())
    c = torch.sparse_coo_tensor(
        indices.to(torch.int64), values, size=(1, total, total)
    ).coalesce()
    existing = _build_interaction_graph(
        False, 2, meta, c.indices().to(torch.int32), c.values()
    )

    torch.manual_seed(520)
    exp_s, exp_a = _bridge.pack_anneal(*annealer_inputs(existing, 2))
    exp_rng = torch.cuda.get_rng_state()
    torch.manual_seed(520)
    act_s, act_a = _bridge.pack_anneal(*annealer_inputs(streamed, 2))
    assert torch.equal(act_s, exp_s) and torch.equal(act_a, exp_a)
    assert torch.equal(torch.cuda.get_rng_state(), exp_rng)


@requires_cuda
def test_empty_single_pose_graph_capture():
    meta = graph_metadata([[]], _CUDA)
    indices, values = score_entries(meta, [])
    expected = _build_interaction_graph(False, 32, meta, indices, values)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        actual = _build_interaction_graph(False, 32, meta, indices, values)
    capture.replay()
    _assert_graphs_equal(actual, expected)


@requires_cuda
def test_captured_seeded_annealer_observes_changed_one_body_energies():
    counts = [[17, 5, 13, 2]]
    meta = graph_metadata(counts, _CUDA)
    indices, values = score_entries(meta, [])
    maximum, arrays = _annealing_inputs(
        staged_graph(meta, [(indices, values)], chunk_size=7)
    )
    inputs = [*arrays, _seeds([41, 839, 107], _CUDA)]

    def anneal(inp):
        return _bridge.pack_anneal(maximum, 7, 8, inp)

    assert torch.count_nonzero(anneal(inputs)[1]).item() == 0
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        scores, choices = anneal(inputs)
    # Without edges, negating increasing one-body scores moves every block's
    # unique minimum from its first rotamer to its last.
    inputs[10].neg_()
    exp_s, exp_c = anneal([x.clone() for x in inputs])
    capture.replay()
    last = torch.tensor(counts[0], device=_CUDA) - 1
    assert torch.equal(choices, last.expand_as(choices))
    assert torch.equal(choices, exp_c) and torch.equal(scores, exp_s)


@requires_cuda
def test_large_single_pose_topology_has_exact_cpu_cuda_parity():
    """Produce identical graph storage across devices without a global hash."""
    counts, edges = [[65] * 129], [(0, 0, 128), (0, 64, 128)]
    graphs = []
    for device in (torch.device("cpu"), _CUDA):
        meta = graph_metadata(counts, device)
        graphs.append(staged_graph(meta, [score_entries(meta, edges)], chunk_size=32))
    _assert_graphs_equal(*graphs, cross_device=True)


@requires_cuda
@pytest.mark.parametrize("permute", [False, True])
def test_streamed_runs_across_chunks_and_page_boundaries(permute):
    # Include a fixed right block and adjacent molten blocks; runs cannot cross boundaries.
    counts = [[3, 5, 1, 8], [2, 0, 4, 5]]
    edges = [(0, 0, j) for j in (1, 2, 3)] + [(1, 0, j) for j in (2, 3)]
    meta = graph_metadata(counts, torch.device("cpu"))
    indices, values = score_entries(meta, edges, duplicate=True)
    if permute:
        order = torch.randperm(len(values), generator=torch.Generator().manual_seed(19))
        indices, values = indices[:, order], values[order]
    graphs = [
        staged_graph(
            tuple(x.to(d) for x in meta),
            list(zip(indices.to(d).split(7, 1), values.to(d).split(7))),
            chunk_size=3,
        )
        for d in ("cpu", "cuda")
    ]
    _assert_graphs_equal(*graphs, cross_device=True)


@requires_cuda
def test_streaming_graph_on_cuda_bounds_memory_by_one_layout():
    """Do not retain every large duplicate term layout across any pass."""
    meta = graph_metadata([[2] * 129], _CUDA)
    edge_entries, edge_values = score_entries(meta, [(0, b, b + 1) for b in range(128)])
    repeats, n_terms = 4000, 6
    layout_bytes = repeats * (
        edge_entries.numel() * edge_entries.element_size()
        + edge_values.numel() * edge_values.element_size()
    )

    def iter_entries(coords, *, retain_shared_dispatch=True, topology_only=False):
        assert not retain_shared_dispatch
        for term in range(n_terms):
            yield term, edge_entries.repeat(1, repeats), edge_values.repeat(repeats)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    graph = _build_streaming_interaction_graph(
        _scorer(iter_entries), torch.empty(0, device=_CUDA), 32, meta
    )
    torch.cuda.synchronize()
    assert graph[15].numel() > 0
    assert (torch.cuda.max_memory_allocated() - allocated_before) < 4 * layout_bytes


@requires_cuda
def test_cuda_streaming_accumulates_small_terms_before_final_rounding():
    """Cancellation must not erase terms that distinguish OptH assignments."""
    meta = graph_metadata([[2, 2, 1]], _CUDA)
    # Self, two-body, fixed-background, and molten/background contributions.
    indices = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 4, 1], [0, 2, 4, 4]], dtype=torch.int32, device=_CUDA
    ).repeat(1, 32)

    def iter_entries(coords, **kwargs):
        for term, val in enumerate((1e8, 1.0, -1e8)):
            yield term, indices, torch.full(
                (indices.shape[1],), val, dtype=torch.float32, device=_CUDA
            )

    for _ in range(3):
        graph = _build_streaming_interaction_graph(
            _scorer(iter_entries), torch.empty(0, device=_CUDA), 32, meta
        )
        assert all(graph[i].dtype == torch.float32 for i in (9, 10, 15))
        _eq(graph[9], torch.tensor([32.0], device=_CUDA))
        _eq(graph[10], torch.tensor([32.0, 32.0, 0.0, 0.0], device=_CUDA))
        _eq(graph[15][graph[15] != 0], torch.tensor([32.0, 32.0], device=_CUDA))


@requires_cuda
def test_cuda_annealer_reuses_order_workspace():
    """The two sequential quench order tables must not coexist in memory."""
    counts = [[2, 2], [0, 0]]
    meta = graph_metadata(counts, _CUDA)
    indices, values = score_entries(meta, [])
    inputs = list(
        annealer_inputs(staged_graph(meta, [(indices, values)], chunk_size=32), 32)
    )
    max_rotamers = 32768
    inputs[0] = max_rotamers
    _bridge.pack_anneal(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    scores, assignments = _bridge.pack_anneal(*inputs)
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - allocated_before
    full_order_bytes = len(counts) * 80 * max_rotamers * 4
    lite_order_bytes = len(counts) * 320 * ((max_rotamers - 1) // 31 + 2) * 4
    assert peak_delta < full_order_bytes + lite_order_bytes // 2
    assert torch.count_nonzero(assignments).item() == 0 and torch.isfinite(scores).all()


@requires_cuda
@pytest.mark.parametrize("chunk_size", [7, 16, 32])
@sparse_annealer_cases
def test_cuda_sparse_annealing_on_side_stream(chunk_size, counts, edges):
    graph, expected = sparse_annealer_graph(counts, edges, _CUDA, chunk_size)
    inputs = annealer_inputs(graph, chunk_size)
    torch.manual_seed(20261006)
    cur_stream, stream = torch.cuda.current_stream(_CUDA), torch.cuda.Stream(
        device=_CUDA
    )
    stream.wait_stream(cur_stream)
    with torch.cuda.stream(stream):
        scores, assignments = _bridge.pack_anneal(*inputs)
    cur_stream.wait_stream(stream)
    _assert_sparse_opt(scores, assignments, expected)


def test_pack_stream_ig_op5_negative_view_writeback_and_version(torch_device):
    """pack_stream_ig(5) writes back negated accumulators and bumps only writable versions."""
    cs = 2
    meta = graph_metadata([[2, 2, 1]], torch_device)
    n_rots_blk, rot_off_blk, blk_for_rot = meta[2], meta[3], meta[-1]
    empty_idx = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    empty_val = torch.empty((0,), dtype=torch.float32, device=torch_device)
    base = list(_build_interaction_graph(False, cs, meta, empty_idx, empty_val))
    indices, values = _entries_to_tensors(
        [(0, 0, 0, 1.5), (0, 0, 2, -2.25), (0, 4, 4, 3.5), (0, 1, 4, 4.0)], torch_device
    )

    blk_adj, orig_to_m = _bridge.pack_stream_ig(0, 0, [n_rots_blk, base[4], empty_val])
    _bridge.pack_stream_ig(1, 0, [blk_for_rot, orig_to_m, blk_adj, indices, values])
    nb_row, nb_blk, nb_ch_off, nb_bs_off, ch_adj = _bridge.pack_stream_ig(
        2, cs, [base[4], blk_adj, empty_val]
    )
    op3 = [
        rot_off_blk,
        blk_for_rot,
        orig_to_m,
        base[4],
        nb_row,
        nb_blk,
        nb_bs_off,
        ch_adj,
        indices,
        values,
    ]
    _bridge.pack_stream_ig(3, cs, op3)

    op4_head, op4_tail = [base[4], nb_row, nb_blk], [nb_bs_off, ch_adj, empty_val]
    nb_ch_off_custom = torch.full_like(nb_ch_off, 7)
    v_off = nb_ch_off_custom._version
    chunk_offsets, ref_e2 = _bridge.pack_stream_ig(
        4, cs, [*op4_head, nb_ch_off_custom, *op4_tail]
    )
    assert nb_ch_off_custom._version == v_off + 1
    assert not torch.equal(nb_ch_off_custom, torch.full_like(nb_ch_off_custom, 7))
    nb_ch_off = nb_ch_off_custom

    # Negative-view writeback on nb_ch_off (slot 3) of pack_stream_ig(4).
    nb_ch_off_base = torch.full_like(nb_ch_off, -7)
    nb_ch_off_neg = nb_ch_off_base._neg_view()
    v_off_neg = nb_ch_off_neg._version
    co_neg, e2_neg = _bridge.pack_stream_ig(
        4, cs, [*op4_head, nb_ch_off_neg, *op4_tail]
    )
    assert nb_ch_off_neg._version == v_off_neg + 1
    assert torch.equal(nb_ch_off_neg, nb_ch_off) and torch.equal(
        nb_ch_off_base, -nb_ch_off
    )
    assert torch.equal(co_neg, chunk_offsets) and e2_neg.shape == ref_e2.shape

    with torch.inference_mode():
        nb_ch_off_inf = torch.full_like(nb_ch_off, 7)
    with pytest.raises(RuntimeError, match="inference tensor"):
        _bridge.pack_stream_ig(4, cs, [*op4_head, nb_ch_off_inf, *op4_tail])

    ref_acc = (torch.zeros_like(base[9]), torch.zeros_like(base[10]), ref_e2)
    common = [
        indices,
        values,
        blk_for_rot,
        orig_to_m,
        rot_off_blk,
        base[7],
        base[4],
        base[5],
        nb_row,
        nb_blk,
        nb_ch_off,
        chunk_offsets,
    ]
    v_val, v_ref = values._version, tuple(t._version for t in ref_acc)
    out_ref = _bridge.pack_stream_ig(5, cs, [*common, *ref_acc])
    assert values._version == v_val
    assert tuple(t._version for t in ref_acc) == tuple(v + 1 for v in v_ref)
    assert all(
        o is r and torch.count_nonzero(r).item() > 0
        for o, r in zip(out_ref, ref_acc, strict=True)
    )

    # Negative-view writeback on all three accumulators (slots 12, 13, 14).
    base_acc = tuple(torch.zeros_like(r) for r in ref_acc)
    neg_acc = tuple(b._neg_view() for b in base_acc)
    v_neg = tuple(n._version for n in neg_acc)
    out_neg = _bridge.pack_stream_ig(5, cs, [*common, *neg_acc])
    assert all(o is n for o, n in zip(out_neg, neg_acc, strict=True))
    assert tuple(n._version for n in neg_acc) == tuple(v + 1 for v in v_neg)
    for n, b, r in zip(neg_acc, base_acc, ref_acc, strict=True):
        _eq(n, r)
        _eq(b, -r)


def _batched_histories():
    return 4 * torch.cuda.get_device_properties(_CUDA).multi_processor_count + 1


@requires_cuda
@pytest.mark.parametrize("hub_degree", [16, 66])
@pytest.mark.parametrize("batched", [False, True], ids=["speculative", "batched"])
def test_cuda_annealer_hub_and_low_degree_bit_exact_with_captured_tile32(
    hub_degree, batched
):
    """Eager degree-aware dispatch must stay bit-exact with captured TileSize=32."""
    n_histories, n_res = _batched_histories() if batched else 8, 67
    meta = graph_metadata([[4] * n_res], _CUDA)
    edges = [(0, 0, i) for i in range(1, hub_degree + 1)]
    if hub_degree == 16:
        edges.extend((0, i, i + 1) for i in range(1, n_res - 1))
    indices, _ = score_entries(meta, edges)
    gen = torch.Generator().manual_seed(17)
    values = torch.randn(indices.size(1), generator=gen)
    values[: 4 * n_res] += (
        torch.randn(n_res, 1, generator=gen).expand(n_res, 4).reshape(-1) * 1e7
    )
    maximum, arrays = _annealing_inputs(
        staged_graph(meta, [(indices, values.to(_CUDA))], chunk_size=16)
    )
    inputs = [*arrays, _seeds([41, 839, 107], _CUDA)]
    eager_s, eager_a = _bridge.pack_anneal(maximum, 16, n_histories, inputs)

    stream = torch.cuda.Stream(device=_CUDA)
    stream.wait_stream(torch.cuda.current_stream(_CUDA))
    with torch.cuda.stream(stream):
        _bridge.pack_anneal(maximum, 16, n_histories, inputs)
    torch.cuda.current_stream(_CUDA).wait_stream(stream)

    captured_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured_graph, stream=stream):
        cap_s, cap_a = _bridge.pack_anneal(maximum, 16, n_histories, inputs)
    captured_graph.replay()
    torch.cuda.synchronize(_CUDA)
    assert torch.equal(eager_s, cap_s) and torch.equal(eager_a, cap_a)


@requires_cuda
def test_cuda_annealer_batched_disables_res_cache_above_256_residues():
    """Batched annealing must disable the per-residue cache above 256 residues."""
    n_histories, n_res, padded_res = _batched_histories(), 257, 1025
    edges = [
        (0, min(i, (i + j) % n_res), max(i, (i + j) % n_res))
        for i in range(n_res)
        for j in (1, 2)
    ]
    seeds = _seeds([41, 839, 107], _CUDA)

    meta = graph_metadata([[4] * n_res], _CUDA)
    indices, _ = score_entries(meta, edges)
    gen = torch.Generator().manual_seed(6)
    values = torch.randn(indices.shape[1], generator=gen)
    values[4 * n_res :].view(-1, 4, 4).add_(
        10000.0 * torch.randn(len(edges), 1, 1, generator=gen)
    )
    max_rot, arrays = _annealing_inputs(
        staged_graph(meta, [(indices, values.to(_CUDA))], chunk_size=16)
    )
    assert arrays[3].shape[1] == n_res
    s_257, a_257 = _bridge.pack_anneal(max_rot, 16, n_histories, [*arrays, seeds])

    # A second pose with 1025 residues forces the uncached batched kernel while
    # keeping pose 0's interaction graph and RNG stream identical.
    pad_meta = graph_metadata(
        [[4] * n_res + [0] * (padded_res - n_res), [2] * padded_res], _CUDA
    )
    pad_idx, _ = score_entries(pad_meta, edges)
    pad_val = torch.zeros(pad_idx.shape[1], dtype=values.dtype)
    pad_val[: 4 * n_res] = values[: 4 * n_res]
    pad_val[4 * n_res + 2 * padded_res :] = values[4 * n_res :]
    pad_max, pad_arr = _annealing_inputs(
        staged_graph(pad_meta, [(pad_idx, pad_val.to(_CUDA))], chunk_size=16)
    )
    assert pad_arr[3].shape[1] == padded_res
    s_pad, a_pad = _bridge.pack_anneal(pad_max, 16, n_histories, [*pad_arr, seeds])
    assert torch.equal(s_257[0], s_pad[0])
    assert torch.equal(a_257[0], a_pad[0, :, :n_res])


def test_bump_check_retains_global_optimum_on_unallocated_chunk():
    """An unallocated chunk pair encodes e2b == 0.0 and must enter the block min."""
    _check_bump_case(
        [[2, 4]],
        [(0, 0, 0, -10.0), *_pair2(0, 2, 50.0), (0, 1, 1, 0.0), (0, 1, 2, 0.0)],
        [[-1, -1]],
        [0, 1, 2, 3, 4, 5],
        expected_molten=[2],
        expected_rots=[6],
    )


def test_bump_check_prunes_clashes_above_1234_identically_on_cpu_and_cuda():
    """Idle CUDA warp lanes must not clamp block-pair minimums to 1234."""
    entries = [
        (0, 0, 0, -2000.0),
        *_pair2(0, 2, 3000.0),
        (0, 1, 1, 0.0),
        *_pair2(1, 2, 0.0),
        (0, 4, 4, 2000.0),
        (0, 5, 5, 2500.0),
    ]
    _check_bump_case(
        [[2, 2, 2]],
        entries,
        [[1, -1, -1]],
        [2, 3, 4, 5],
        expected_molten=[2],
        expected_rots=[4],
    )


def test_bump_check_handles_infinite_and_nan_energies_on_cpu_and_cuda():
    """Bump-check bounds preserve -inf/+inf and ignore NaN partners when valid partners exist."""
    nan = float("nan")
    cases = (
        (
            [(0, 0, 0, 10.0), *_dup_pair2(0, 2, -2e38), (0, 1, 1, 0.0)],
            [[-1, -1]],
            [0, 1, 2, 3],
        ),
        ([(0, 0, 0, 0.0), *_dup_pair2(0, 2, 2e38), (0, 1, 1, 0.0)], [[1, -1]], [2, 3]),
        ([(0, 0, 0, 0.0), *_pair2(0, 2, nan), (0, 1, 1, 0.0)], [[1, -1]], [2, 3]),
        ([(0, 0, 0, 0.0), (0, 0, 0, 0.0), *_pair2(1, 2, nan)], [[0, -1]], [2, 3]),
        ([*_pair2(0, 2, nan), *_pair2(1, 2, nan)], [[-1, -1]], [0, 1, 2, 3]),
    )
    for entries, fixed, kept in cases:
        _check_bump_case(
            [[2, 2]], entries, fixed, kept, equal_nan=True, check_block_invariant=True
        )


def test_bump_check_accumulates_bounds_in_fp64_on_cpu_and_cuda():
    """Bump-check lower-bound accumulation in FP64 avoids intermediate FP32 overflow."""
    big = float(2**127)
    entries = [
        (0, 0, 0, big),
        (0, 1, 1, 1.0),
        *_pair2(0, 2, big),
        *_pair2(0, 4, -big),
        *_pair2(0, 6, -big),
    ]
    _check_bump_case([[2, 2, 2, 2]], entries, [[-1, -1, -1, -1]], list(range(8)))


@requires_cuda
@pytest.mark.parametrize(
    ("n_poses", "n_res", "n_trajectories"),
    [(8, 32, 128), (8, 280, 128), (70, 16, 5), (70, 260, 5)],
)
def test_cuda_batched_annealer_short_and_mid_cache(n_poses, n_res, n_trajectories):
    """Batched CUDA annealing reaches exact optima across short_cache, mid_cache
    (>256 residues), packed edges, and non-multiple-of-4 trajectory counts."""
    counts = [[2] * n_res for _ in range(n_poses - 1)] + [[0] * n_res]
    edges = [
        (p, i, i + 1)
        for p in range(n_poses - 1)
        for i in range(0, min(n_res - 1, 24), 2)
    ]
    graph, expected = sparse_annealer_graph(counts, edges, _CUDA, chunk_size=32)
    maximum, arrays = _annealing_inputs(graph)

    torch.manual_seed(0)
    scores, assigns = _bridge.pack_anneal(maximum, 32, n_trajectories, arrays)
    rng_after = torch.cuda.get_rng_state()
    torch.manual_seed(0)
    scores2, assigns2 = _bridge.pack_anneal(maximum, 32, n_trajectories, arrays)
    assert torch.equal(scores, scores2) and torch.equal(assigns, assigns2)
    assert torch.equal(rng_after, torch.cuda.get_rng_state())
    _assert_sparse_opt(scores, assigns, expected)


@requires_cuda
@pytest.mark.parametrize("n_poses", [9, 1])
@pytest.mark.parametrize("n_res", [255, 257])
def test_cuda_annealer_two_sided_avoids_fp32_cancellation(n_poses, n_res):
    """Two-sided move evaluation preserves sub-ULP pair deltas when large
    shared pair terms (B = 2^25, 1.0) cancel across rotamers (h = 2^-24)."""
    big, tiny = float(2**25), float(2**-24)
    entries = [
        (0, 0, 0, tiny / 2.0),
        *_pair2(0, 2, big),
        *_pair2(0, 4, 1.0),
        *_pair2(1, 2, big),
        *_pair2(1, 4, 1.0),
        *_pair2(1, 6, tiny),
        (0, 8, 8, -big),
        (0, 9, 9, -big),
        (0, 10, 10, -1.0),
        (0, 11, 11, -1.0),
    ]
    scores, assigns = _anneal_entries(_padded_counts([2] * n_res, n_poses), entries)
    assert torch.isfinite(scores).all()
    _assert_const(assigns[0, :, 0], 0)
    _assert_const(scores[0], tiny / 2.0)


@requires_cuda
@pytest.mark.parametrize("n_poses", [9, 1])
@pytest.mark.parametrize("n_res", [255, 257])
def test_cuda_annealer_two_sided_avoids_finite_extreme_nan(n_poses, n_res):
    """Two-sided move evaluation handles extreme finite pair terms
    (a = 3 * 2^103, b = -FLT_MAX) without intermediate overflow or NaN."""
    a, b = float(3.0 * (2.0**103)), -float(torch.finfo(torch.float32).max)
    entries = [
        *_pair2(0, 2, a),
        *_pair2(0, 4, b),
        *_pair2(1, 2, a),
        *_pair2(1, 4, b),
        *_pair2(1, 6, 1.0),
    ]
    scores, assigns = _anneal_entries(_padded_counts([2] * n_res, n_poses), entries)
    assert torch.isfinite(scores).all() and not torch.isnan(scores).any()
    _assert_const(assigns[0, :, 0], 0)


@requires_cuda
@pytest.mark.parametrize("n_poses,n_high", [(1, 4), (350, 4)])
@pytest.mark.parametrize("case", ["cancellation", "flt_max_overflow"])
def test_cuda_annealer_fp64_delta_repros(n_poses, n_high, case):
    """FP64 per-edge delta evaluation and Metropolis acceptance avoid both FP32
    subtraction rounding ([2^25, -2^25] vs [1, 0]) and FP32 difference overflow
    ([FLT_MAX, -FLT_MAX] vs [-FLT_MAX, FLT_MAX/2]) on spec and batch kernels."""
    if case == "cancellation":
        big = float(2**25)
        entries = [*_pair2(0, 2, big), *_pair2(0, 4, -big), *_pair2(1, 2, 1.0)]
        seeds, exp_rot, exp_score = [3, 1, 2], 0, 0.0
    else:
        fm = float(torch.finfo(torch.float32).max)
        entries = [
            *_pair2(0, 2, fm),
            *_pair2(0, 4, -fm),
            *_pair2(1, 2, -fm),
            *_pair2(1, 4, fm / 2.0),
        ]
        seeds, exp_rot, exp_score = [4, 1, 2], 1, -fm / 2.0

    scores, assigns = _anneal_entries(
        _padded_counts([2, 2, 2], n_poses), entries, n_trajectories=n_high, seeds=seeds
    )
    assert torch.isfinite(scores).all()
    _assert_const(assigns[0, :, 0], exp_rot)
    _assert_const(scores[0], exp_score)


@requires_cuda
def test_cuda_batched_annealer_racecheck_repro():
    """350 poses with 1 active 4-residue pose and 4 high trajectories exercises
    the 64-thread batch kernel without WAR hazards on shared cur_rot."""
    counts = _padded_counts([2, 2, 2, 2], 350)
    edges = [(0, i, j) for i in range(4) for j in range(i + 1, 4)]
    graph, expected = sparse_annealer_graph(counts, edges, _CUDA, chunk_size=32)
    maximum, arrays = _annealing_inputs(graph)
    scores, assigns = _bridge.pack_anneal(
        maximum, 32, 4, [*arrays, _seeds([7, 11, 13], _CUDA)]
    )
    _assert_sparse_opt(scores, assigns, expected)


@requires_cuda
@pytest.mark.parametrize("degree", [32, 33, 64, 65])
@pytest.mark.parametrize("same_chunk", [True, False])
def test_cuda_annealer_degree_boundaries(degree, same_chunk):
    """Edge-loop dispatch boundaries (deg 32/33/64/65, same/different chunk)
    must include the decisive interaction on the final edge."""
    n_rots0, opt_rot0 = (2, 1) if same_chunk else (33, 32)
    entries = [(0, r, r, 1000.0) for r in range(1, opt_rot0)]
    for nb in range(1, degree + 1):
        nb_rot0 = n_rots0 + 2 * (nb - 1)
        e_a, e_b = (1.0, 1.0) if nb < degree else (10.0, -10.0)
        entries.extend(
            [
                (0, nb_rot0 + 1, nb_rot0 + 1, 5.0),
                *_pair2(0, nb_rot0, e_a),
                *_pair2(opt_rot0, nb_rot0, e_b),
            ]
        )

    scores, assigns = _anneal_entries(
        [[n_rots0] + [2] * degree], entries, n_trajectories=4, seeds=[17, 19, 23]
    )
    _assert_const(assigns[0, :, 0], opt_rot0)
    assert torch.count_nonzero(assigns[0, :, 1:]).item() == 0
    _assert_const(scores[0], float(degree - 1) - 10.0)


@requires_cuda
@pytest.mark.parametrize(
    ("counts", "expected_last"),
    [([[65535]], 65534), ([[65536]], 65535), ([[65537]], 65536), ([[65537, 2]], 65536)],
)
def test_cuda_annealer_rotamer_count_uint16_boundary(counts, expected_last):
    """Shared uint16 cache vs int32 global fallback around 65535/65536/65537
    rotamers must never truncate the optimal final rotamer index."""
    if len(counts[0]) == 1:
        entries, exp_score = [(0, expected_last, expected_last, -10.0)], -10.0
    else:
        nb_rot1 = counts[0][0] + 1
        entries = [
            (0, expected_last, expected_last, -5.0),
            (0, nb_rot1, nb_rot1, -5.0),
            (0, expected_last, nb_rot1, -10.0),
        ]
        exp_score = -20.0

    scores, assigns = _anneal_entries(
        counts, entries, n_trajectories=4, seeds=[29, 31, 37]
    )
    _assert_const(assigns[0, :, 0], expected_last)
    if len(counts[0]) == 2:
        _assert_const(assigns[0, :, 1], 1)
    _assert_const(scores[0], exp_score)


@requires_cuda
def test_cuda_annealer_reverse_offset_above_21bit_pack_limit():
    """Reverse chunk-offset indices >= 2^21 must disable 21-bit edge packing
    and evaluate exact pair energies without truncating the offset."""
    meta = graph_metadata([[2, 2]], _CUDA)
    indices, values = _entries_to_tensors(
        [(0, 0, 2, 10.0), (0, 0, 3, 5.0), (0, 1, 2, 5.0), (0, 1, 3, -10.0)], _CUDA
    )
    maximum, arrays = _annealing_inputs(
        _build_interaction_graph(False, 32, meta, indices, values)
    )
    pad, arrays = 1 << 21, list(arrays)
    orig_nb_off, orig_ch_off, orig_e2b = arrays[8], arrays[9], arrays[11]
    pad_e2b = torch.cat(
        [orig_e2b, torch.full((4,), 100.0, dtype=orig_e2b.dtype, device=_CUDA)]
    )
    pad_ch_off = torch.full(
        (pad + orig_ch_off.numel(),), -1, dtype=orig_ch_off.dtype, device=_CUDA
    )
    pad_ch_off[:2], pad_ch_off[pad:] = orig_e2b.numel(), orig_ch_off
    arrays[8], arrays[9], arrays[11] = orig_nb_off + pad, pad_ch_off, pad_e2b

    scores, assigns = _bridge.pack_anneal(
        maximum, 32, 4, [*arrays, _seeds([41, 43, 47], _CUDA)]
    )
    _assert_const(assigns[0], 1)
    _assert_const(scores[0], -10.0)


@requires_cuda
def test_segmented_annealer_sort_preserves_tied_survivors():
    layout = graph_metadata([[4] * 5], _CUDA)
    indices, values = score_entries(layout, [])
    maximum, arrays = _annealing_inputs(
        _build_interaction_graph(False, 32, layout, indices, values.zero_())
    )
    seeds = _seeds([4, 21, 60], _CUDA)

    def run(high):
        return _bridge.pack_anneal(maximum, 32, high, [*arrays, seeds])[1]

    ref = run(128)
    assert ref.unique(dim=1).size(1) > 1 and torch.equal(
        run(3301)[:, : ref.size(1)], ref
    )


def test_topology_replay_snapshots_reused_index_buffer(torch_device):
    meta = graph_metadata([[3, 3, 3]], torch_device)
    indices, values = score_entries(meta, [(0, 0, 1), (0, 1, 2)])
    indices[:, -1] = indices[:, -2]
    pages, visits = list(indices.split(9, dim=1)), []

    def iter_entries(coords, *, topology_only, **kwargs):
        if not topology_only:
            yield None, indices, values
            return
        visits.append(0)
        buf = torch.empty_like(pages[0])
        for page in pages:
            visits[-1] += 1
            buf.copy_(page)
            yield None, buf, values[:0]
        buf[2, -1] = 8

    actual = _build_streaming_interaction_graph(_scorer(iter_entries), values, 2, meta)
    expected = _build_interaction_graph(False, 2, meta, indices, values)
    assert visits == [3, 2]
    _assert_graphs_equal(actual, expected)


def test_single_pose_parallel_accumulation_preserves_entry_order():
    meta = graph_metadata([[2, 1, 2, 1]], torch.device("cpu"))
    pairs = [(0, 0), (2, 0), (3, 0), (0, 3), (3, 5), (5, 2), (2, 5)]
    left, right = zip(*pairs)
    i = torch.tensor([[0] * len(pairs), left, right], dtype=torch.int32)
    v = torch.tensor([1e8, 1.0, -1e8]).repeat_interleave(len(pairs))
    repeats, prev_threads = 2000, torch.get_num_threads()
    try:
        torch.set_num_threads(max(2, prev_threads))
        actual = _build_interaction_graph(
            False, 2, meta, i.repeat(1, 3 * repeats), v.repeat(repeats)
        )
    finally:
        torch.set_num_threads(prev_threads)
    _assert_graphs_equal(
        actual, _build_interaction_graph(False, 2, meta, i.repeat(1, 3), v)
    )
