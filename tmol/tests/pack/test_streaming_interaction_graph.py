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


def _eq(a, b, *, equal_nan=False):
    assert_close(a, b, rtol=0, atol=0, equal_nan=equal_nan)


def _entries(entries, dev):
    p, i, j, v = zip(*entries, strict=True)
    return (
        torch.tensor([p, i, j], dtype=torch.int32, device=dev),
        torch.tensor(v, dtype=torch.float32, device=dev),
    )


def _seeds(vals, dev=_CUDA):
    return torch.tensor(vals, dtype=torch.int64, device=dev)


def _pad(active, n_poses):
    return [active] + [[0] * len(active) for _ in range(n_poses - 1)]


def _pair2(rot, start, val):
    return [(0, rot, start, val), (0, rot, start + 1, val)]


def _pairs(rot, *sv):
    return [e for s, v in sv for e in _pair2(rot, s, v)]


def _diag(*rv):
    return [(0, r, r, v) for r, v in rv]


def _dup_pair2(rot, start, val):
    return [(0, rot, start, val)] * 2 + [(0, rot, start + 1, val)] * 2


def _scorer(fn):
    return type("_S", (), {"_iter_weighted_sparse_entries": staticmethod(fn)})()


def _const(t, val):
    assert torch.equal(t, torch.full_like(t, val))


def _sparse_opt(scores, assigns, exp):
    assert torch.count_nonzero(assigns).item() == 0
    assert torch.equal(scores, scores.new_tensor(exp)[:, None].expand_as(scores))


def _graphs_eq(a, b, *, equal_nan=False, cross_device=False):
    for ta, tb in zip(a, b, strict=True):
        _eq(ta, tb.cpu() if cross_device else tb, equal_nan=equal_nan)


def _anneal_rng(seed, graph, chunk_size):
    torch.manual_seed(seed)
    scores, assigns = _bridge.pack_anneal(*annealer_inputs(graph, chunk_size))
    return scores, assigns, torch.cuda.get_rng_state()


def _side_stream(fn, stream=None):
    cur = torch.cuda.current_stream(_CUDA)
    side = torch.cuda.Stream(device=_CUDA) if stream is None else stream
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        out = fn()
    cur.wait_stream(side)
    return out, side


def _peak_delta(fn):
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() - before


def _capture(fn, stream=None):
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, **({} if stream is None else {"stream": stream})):
        out = fn()
    cg.replay()
    return out, cg


def _bump_case(
    counts,
    entries,
    fixed,
    kept,
    *,
    molten=None,
    rots=None,
    equal_nan=False,
    check_inv=False,
):
    devs = [torch.device("cpu"), *([_CUDA] if torch.cuda.is_available() else [])]
    graphs = []
    for dev in devs:
        g = _build_interaction_graph(
            True, 2, graph_metadata(counts, dev), *_entries(entries, dev)
        )
        if molten is not None:
            assert g[1].tolist() == molten
        if rots is not None:
            assert g[2].tolist() == rots
        assert g[7].tolist() == fixed and g[8].tolist() == kept
        if check_inv:
            assert int(g[1][0].item()) + sum(x != -1 for x in g[7][0].tolist()) == len(
                counts[0]
            )
        graphs.append(g)
    if len(graphs) == 2:
        _graphs_eq(*graphs, equal_nan=equal_nan, cross_device=True)


def _anneal_entries(counts, entries, dev=_CUDA, *, cs=32, n_traj=128, seeds=None):
    g = _build_interaction_graph(
        False, cs, graph_metadata(counts, dev), *_entries(entries, dev)
    )
    mx, arrays = _annealing_inputs(g)
    if seeds is None:
        torch.manual_seed(0)
        inp = arrays
    else:
        inp = [*arrays, _seeds(seeds, dev)]
    return _bridge.pack_anneal(mx, cs, n_traj, inp)


def _batched_histories():
    return 4 * torch.cuda.get_device_properties(_CUDA).multi_processor_count + 1


@requires_cuda
def test_streaming_graph_on_cuda_preserves_assignments_and_rng_advancement():
    meta = graph_metadata([[3, 2, 2, 1]], _CUDA)
    edges = [(0, i, j) for i in range(4) for j in range(i + 1, 4)]
    idx, vals = score_entries(meta, edges, duplicate=True)
    mid = idx.shape[1] // 2
    streamed = staged_graph(
        meta, [(idx[:, :mid], vals[:mid]), (idx[:, mid:], vals[mid:])], chunk_size=2
    )
    tot = int(meta[0].sum())
    c = torch.sparse_coo_tensor(
        idx.to(torch.int64), vals, size=(1, tot, tot)
    ).coalesce()
    existing = _build_interaction_graph(
        False, 2, meta, c.indices().to(torch.int32), c.values()
    )
    exp = _anneal_rng(520, existing, 2)
    act = _anneal_rng(520, streamed, 2)
    assert all(torch.equal(a, b) for a, b in zip(act, exp, strict=True))


@requires_cuda
def test_empty_single_pose_graph_capture():
    meta = graph_metadata([[]], _CUDA)
    idx, vals = score_entries(meta, [])
    exp = _build_interaction_graph(False, 32, meta, idx, vals)
    act, _ = _capture(lambda: _build_interaction_graph(False, 32, meta, idx, vals))
    _graphs_eq(act, exp)


@requires_cuda
def test_captured_seeded_annealer_observes_changed_one_body_energies():
    counts = [[17, 5, 13, 2]]
    meta = graph_metadata(counts, _CUDA)
    mx, arrays = _annealing_inputs(
        staged_graph(meta, [score_entries(meta, [])], chunk_size=7)
    )
    inp = [*arrays, _seeds([41, 839, 107])]

    def run(x):
        return _bridge.pack_anneal(mx, 7, 8, x)

    assert torch.count_nonzero(run(inp)[1]).item() == 0
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        scores, choices = run(inp)
    # Without edges, negating increasing one-body scores moves every block's
    # unique minimum from its first rotamer to its last.
    inp[10].neg_()
    es, ec = run([x.clone() for x in inp])
    cg.replay()
    assert torch.equal(
        choices, (torch.tensor(counts[0], device=_CUDA) - 1).expand_as(choices)
    )
    assert torch.equal(choices, ec) and torch.equal(scores, es)


@requires_cuda
def test_large_single_pose_topology_has_exact_cpu_cuda_parity():
    """Produce identical graph storage across devices without a global hash."""
    counts, edges = [[65] * 129], [(0, 0, 128), (0, 64, 128)]
    gs = []
    for d in (torch.device("cpu"), _CUDA):
        m = graph_metadata(counts, d)
        gs.append(staged_graph(m, [score_entries(m, edges)], chunk_size=32))
    _graphs_eq(*gs, cross_device=True)


@requires_cuda
@pytest.mark.parametrize("permute", [False, True])
def test_streamed_runs_across_chunks_and_page_boundaries(permute):
    # Include a fixed right block and adjacent molten blocks; runs cannot cross boundaries.
    counts = [[3, 5, 1, 8], [2, 0, 4, 5]]
    edges = [(0, 0, j) for j in (1, 2, 3)] + [(1, 0, j) for j in (2, 3)]
    meta = graph_metadata(counts, torch.device("cpu"))
    idx, vals = score_entries(meta, edges, duplicate=True)
    if permute:
        order = torch.randperm(len(vals), generator=torch.Generator().manual_seed(19))
        idx, vals = idx[:, order], vals[order]
    gs = [
        staged_graph(
            tuple(x.to(d) for x in meta),
            list(zip(idx.to(d).split(7, 1), vals.to(d).split(7), strict=True)),
            chunk_size=3,
        )
        for d in ("cpu", "cuda")
    ]
    _graphs_eq(*gs, cross_device=True)


@requires_cuda
def test_streaming_graph_on_cuda_bounds_memory_by_one_layout():
    """Do not retain every large duplicate term layout across any pass."""
    meta = graph_metadata([[2] * 129], _CUDA)
    ei, ev = score_entries(meta, [(0, b, b + 1) for b in range(128)])
    rep, n_terms = 4000, 6
    nbytes = rep * (ei.numel() * ei.element_size() + ev.numel() * ev.element_size())

    def gen(coords, *, retain_shared_dispatch=True, topology_only=False):
        assert not retain_shared_dispatch
        for t in range(n_terms):
            yield t, ei.repeat(1, rep), ev.repeat(rep)

    torch.cuda.empty_cache()
    g, delta = _peak_delta(
        lambda: _build_streaming_interaction_graph(
            _scorer(gen), torch.empty(0, device=_CUDA), 32, meta
        )
    )
    assert g[15].numel() > 0 and delta < 4 * nbytes


@requires_cuda
def test_cuda_streaming_accumulates_small_terms_before_final_rounding():
    """Cancellation must not erase terms that distinguish OptH assignments."""
    meta = graph_metadata([[2, 2, 1]], _CUDA)
    # Self, two-body, fixed-background, and molten/background contributions.
    idx = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 4, 1], [0, 2, 4, 4]], dtype=torch.int32, device=_CUDA
    ).repeat(1, 32)

    def gen(coords, **kw):
        for t, v in enumerate((1e8, 1.0, -1e8)):
            yield t, idx, torch.full(
                (idx.shape[1],), v, dtype=torch.float32, device=_CUDA
            )

    for _ in range(3):
        g = _build_streaming_interaction_graph(
            _scorer(gen), torch.empty(0, device=_CUDA), 32, meta
        )
        assert all(g[i].dtype == torch.float32 for i in (9, 10, 15))
        _eq(g[9], torch.tensor([32.0], device=_CUDA))
        _eq(g[10], torch.tensor([32.0, 32.0, 0.0, 0.0], device=_CUDA))
        _eq(g[15][g[15] != 0], torch.tensor([32.0, 32.0], device=_CUDA))


@requires_cuda
def test_cuda_annealer_reuses_order_workspace():
    """The two sequential quench order tables must not coexist in memory."""
    counts, mx = [[2, 2], [0, 0]], 32768
    meta = graph_metadata(counts, _CUDA)
    inp = list(
        annealer_inputs(
            staged_graph(meta, [score_entries(meta, [])], chunk_size=32), 32
        )
    )
    inp[0] = mx
    _bridge.pack_anneal(*inp)
    torch.cuda.synchronize()
    (scores, assigns), delta = _peak_delta(lambda: _bridge.pack_anneal(*inp))
    full_b = len(counts) * 80 * mx * 4
    lite_b = len(counts) * 320 * ((mx - 1) // 31 + 2) * 4
    assert delta < full_b + lite_b // 2
    assert torch.count_nonzero(assigns).item() == 0 and torch.isfinite(scores).all()


@requires_cuda
@pytest.mark.parametrize("chunk_size", [7, 16, 32])
@sparse_annealer_cases
def test_cuda_sparse_annealing_on_side_stream(chunk_size, counts, edges):
    g, exp = sparse_annealer_graph(counts, edges, _CUDA, chunk_size)
    inp = annealer_inputs(g, chunk_size)
    torch.manual_seed(20261006)
    (scores, assigns), _ = _side_stream(lambda: _bridge.pack_anneal(*inp))
    _sparse_opt(scores, assigns, exp)


def test_pack_stream_ig_op5_negative_view_writeback_and_version(torch_device):
    """pack_stream_ig(5) writes back negated accumulators and bumps only writable versions."""
    cs, meta = 2, graph_metadata([[2, 2, 1]], torch_device)
    n_rots, rot_off, blk_rot = meta[2], meta[3], meta[-1]
    e_idx = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    e_val = torch.empty((0,), dtype=torch.float32, device=torch_device)
    base = list(_build_interaction_graph(False, cs, meta, e_idx, e_val))
    idx, vals = _entries(
        [(0, 0, 0, 1.5), (0, 0, 2, -2.25), (0, 4, 4, 3.5), (0, 1, 4, 4.0)], torch_device
    )

    adj, o2m = _bridge.pack_stream_ig(0, 0, [n_rots, base[4], e_val])
    _bridge.pack_stream_ig(1, 0, [blk_rot, o2m, adj, idx, vals])
    nb_r, nb_b, nb_co, nb_bo, ch_adj = _bridge.pack_stream_ig(
        2, cs, [base[4], adj, e_val]
    )
    op3 = [rot_off, blk_rot, o2m, base[4], nb_r, nb_b, nb_bo, ch_adj, idx, vals]
    _bridge.pack_stream_ig(3, cs, op3)

    h4, t4 = [base[4], nb_r, nb_b], [nb_bo, ch_adj, e_val]
    nb_co = torch.full_like(nb_co, 7)
    v0 = nb_co._version
    co, ref_e2 = _bridge.pack_stream_ig(4, cs, [*h4, nb_co, *t4])
    assert nb_co._version == v0 + 1 and not torch.equal(
        nb_co, torch.full_like(nb_co, 7)
    )

    # Negative-view writeback on nb_ch_off (slot 3) of pack_stream_ig(4).
    co_base = torch.full_like(nb_co, -7)
    co_neg_in = co_base._neg_view()
    vn = co_neg_in._version
    co_neg, e2_neg = _bridge.pack_stream_ig(4, cs, [*h4, co_neg_in, *t4])
    assert co_neg_in._version == vn + 1
    assert torch.equal(co_neg_in, nb_co) and torch.equal(co_base, -nb_co)
    assert torch.equal(co_neg, co) and e2_neg.shape == ref_e2.shape

    with torch.inference_mode():
        co_inf = torch.full_like(nb_co, 7)
    with pytest.raises(RuntimeError, match="inference tensor"):
        _bridge.pack_stream_ig(4, cs, [*h4, co_inf, *t4])

    ref_acc = (torch.zeros_like(base[9]), torch.zeros_like(base[10]), ref_e2)
    c5 = [
        idx,
        vals,
        blk_rot,
        o2m,
        rot_off,
        base[7],
        base[4],
        base[5],
        nb_r,
        nb_b,
        nb_co,
        co,
    ]
    vv, vr = vals._version, tuple(t._version for t in ref_acc)
    out_ref = _bridge.pack_stream_ig(5, cs, [*c5, *ref_acc])
    assert vals._version == vv and tuple(t._version for t in ref_acc) == tuple(
        v + 1 for v in vr
    )
    assert all(
        o is r and torch.count_nonzero(r).item() > 0
        for o, r in zip(out_ref, ref_acc, strict=True)
    )

    # Negative-view writeback on all three accumulators (slots 12, 13, 14).
    b_acc = tuple(torch.zeros_like(r) for r in ref_acc)
    n_acc = tuple(b._neg_view() for b in b_acc)
    vn5 = tuple(n._version for n in n_acc)
    out_neg = _bridge.pack_stream_ig(5, cs, [*c5, *n_acc])
    assert all(o is n for o, n in zip(out_neg, n_acc, strict=True))
    assert tuple(n._version for n in n_acc) == tuple(v + 1 for v in vn5)
    for n, b, r in zip(n_acc, b_acc, ref_acc, strict=True):
        _eq(n, r)
        _eq(b, -r)


@requires_cuda
@pytest.mark.parametrize("hub_degree", [16, 66])
@pytest.mark.parametrize("batched", [False, True], ids=["speculative", "batched"])
def test_cuda_annealer_hub_and_low_degree_bit_exact_with_captured_tile32(
    hub_degree, batched
):
    """Eager degree-aware dispatch must stay bit-exact with captured TileSize=32."""
    n_hist, n_res = _batched_histories() if batched else 8, 67
    meta = graph_metadata([[4] * n_res], _CUDA)
    edges = [(0, 0, i) for i in range(1, hub_degree + 1)]
    if hub_degree == 16:
        edges.extend((0, i, i + 1) for i in range(1, n_res - 1))
    idx, _ = score_entries(meta, edges)
    gen = torch.Generator().manual_seed(17)
    vals = torch.randn(idx.size(1), generator=gen)
    vals[: 4 * n_res] += (
        torch.randn(n_res, 1, generator=gen).expand(n_res, 4).reshape(-1) * 1e7
    )
    mx, arrays = _annealing_inputs(
        staged_graph(meta, [(idx, vals.to(_CUDA))], chunk_size=16)
    )
    inp = [*arrays, _seeds([41, 839, 107])]

    def run():
        return _bridge.pack_anneal(mx, 16, n_hist, inp)

    es, ea = run()
    _, stream = _side_stream(run)
    (cs, ca), _ = _capture(run, stream=stream)
    torch.cuda.synchronize(_CUDA)
    assert torch.equal(es, cs) and torch.equal(ea, ca)


@requires_cuda
def test_cuda_annealer_batched_disables_res_cache_above_256_residues():
    """Batched annealing must disable the per-residue cache above 256 residues."""
    n_hist, n_res, pad_res = _batched_histories(), 257, 1025
    edges = [
        (0, min(i, (i + j) % n_res), max(i, (i + j) % n_res))
        for i in range(n_res)
        for j in (1, 2)
    ]
    seeds = _seeds([41, 839, 107])

    def run(meta, idx, vals, width):
        mx, arrays = _annealing_inputs(
            staged_graph(meta, [(idx, vals.to(_CUDA))], chunk_size=16)
        )
        assert arrays[3].shape[1] == width
        return _bridge.pack_anneal(mx, 16, n_hist, [*arrays, seeds])

    meta = graph_metadata([[4] * n_res], _CUDA)
    idx, _ = score_entries(meta, edges)
    gen = torch.Generator().manual_seed(6)
    vals = torch.randn(idx.shape[1], generator=gen)
    vals[4 * n_res :].view(-1, 4, 4).add_(
        10000.0 * torch.randn(len(edges), 1, 1, generator=gen)
    )
    s0, a0 = run(meta, idx, vals, n_res)

    # A second pose with 1025 residues forces the uncached batched kernel while
    # keeping pose 0's interaction graph and RNG stream identical.
    pm = graph_metadata([[4] * n_res + [0] * (pad_res - n_res), [2] * pad_res], _CUDA)
    pi, _ = score_entries(pm, edges)
    pv = torch.zeros(pi.shape[1], dtype=vals.dtype)
    pv[: 4 * n_res], pv[4 * n_res + 2 * pad_res :] = (
        vals[: 4 * n_res],
        vals[4 * n_res :],
    )
    s1, a1 = run(pm, pi, pv, pad_res)
    assert torch.equal(s0[0], s1[0]) and torch.equal(a0[0], a1[0, :, :n_res])


def test_bump_check_retains_global_optimum_on_unallocated_chunk():
    """An unallocated chunk pair encodes e2b == 0.0 and must enter the block min."""
    _bump_case(
        [[2, 4]],
        [(0, 0, 0, -10.0), *_pair2(0, 2, 50.0), (0, 1, 1, 0.0), (0, 1, 2, 0.0)],
        [[-1, -1]],
        [0, 1, 2, 3, 4, 5],
        molten=[2],
        rots=[6],
    )


def test_bump_check_prunes_clashes_above_1234_identically_on_cpu_and_cuda():
    """Idle CUDA warp lanes must not clamp block-pair minimums to 1234."""
    _bump_case(
        [[2, 2, 2]],
        [
            *_diag((0, -2000.0), (1, 0.0), (4, 2000.0), (5, 2500.0)),
            *_pair2(0, 2, 3000.0),
            *_pair2(1, 2, 0.0),
        ],
        [[1, -1, -1]],
        [2, 3, 4, 5],
        molten=[2],
        rots=[4],
    )


def test_bump_check_handles_infinite_and_nan_energies_on_cpu_and_cuda():
    """Bump-check bounds preserve -inf/+inf and ignore NaN partners when valid partners exist."""
    nan = float("nan")
    for entries, fixed, kept in (
        (
            [(0, 0, 0, 10.0), *_dup_pair2(0, 2, -2e38), (0, 1, 1, 0.0)],
            [[-1, -1]],
            [0, 1, 2, 3],
        ),
        ([(0, 0, 0, 0.0), *_dup_pair2(0, 2, 2e38), (0, 1, 1, 0.0)], [[1, -1]], [2, 3]),
        ([(0, 0, 0, 0.0), *_pair2(0, 2, nan), (0, 1, 1, 0.0)], [[1, -1]], [2, 3]),
        ([(0, 0, 0, 0.0), (0, 0, 0, 0.0), *_pair2(1, 2, nan)], [[0, -1]], [2, 3]),
        ([*_pair2(0, 2, nan), *_pair2(1, 2, nan)], [[-1, -1]], [0, 1, 2, 3]),
    ):
        _bump_case([[2, 2]], entries, fixed, kept, equal_nan=True, check_inv=True)


def test_bump_check_accumulates_bounds_in_fp64_on_cpu_and_cuda():
    """Bump-check lower-bound accumulation in FP64 avoids intermediate FP32 overflow."""
    big = float(2**127)
    _bump_case(
        [[2, 2, 2, 2]],
        [*_diag((0, big), (1, 1.0)), *_pairs(0, (2, big), (4, -big), (6, -big))],
        [[-1, -1, -1, -1]],
        list(range(8)),
    )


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
    g, exp = sparse_annealer_graph(counts, edges, _CUDA, chunk_size=32)
    mx, arrays = _annealing_inputs(g)
    torch.manual_seed(0)
    scores1, assigns1 = _bridge.pack_anneal(mx, 32, n_trajectories, arrays)
    rng1 = torch.cuda.get_rng_state()
    torch.manual_seed(0)
    scores2, assigns2 = _bridge.pack_anneal(mx, 32, n_trajectories, arrays)
    rng2 = torch.cuda.get_rng_state()
    assert torch.equal(scores1, scores2)
    assert torch.equal(assigns1, assigns2)
    assert torch.equal(rng1, rng2)
    _sparse_opt(scores1, assigns1, exp)


@requires_cuda
@pytest.mark.parametrize("n_poses", [9, 1])
@pytest.mark.parametrize("n_res", [255, 257])
def test_cuda_annealer_two_sided_avoids_fp32_cancellation(n_poses, n_res):
    """Two-sided move evaluation preserves sub-ULP pair deltas when large
    shared pair terms (B = 2^25, 1.0) cancel across rotamers (h = 2^-24)."""
    big, tiny = float(2**25), float(2**-24)
    entries = [
        *_diag((0, tiny / 2.0), (8, -big), (9, -big), (10, -1.0), (11, -1.0)),
        *_pairs(0, (2, big), (4, 1.0)),
        *_pairs(1, (2, big), (4, 1.0), (6, tiny)),
    ]
    scores, assigns = _anneal_entries(_pad([2] * n_res, n_poses), entries)
    assert torch.isfinite(scores).all()
    _const(assigns[0, :, 0], 0)
    _const(scores[0], tiny / 2.0)


@requires_cuda
@pytest.mark.parametrize("n_poses", [9, 1])
@pytest.mark.parametrize("n_res", [255, 257])
def test_cuda_annealer_two_sided_avoids_finite_extreme_nan(n_poses, n_res):
    """Two-sided move evaluation handles extreme finite pair terms
    (a = 3 * 2^103, b = -FLT_MAX) without intermediate overflow or NaN."""
    a, b = float(3.0 * (2.0**103)), -float(torch.finfo(torch.float32).max)
    entries = [*_pairs(0, (2, a), (4, b)), *_pairs(1, (2, a), (4, b), (6, 1.0))]
    scores, assigns = _anneal_entries(_pad([2] * n_res, n_poses), entries)
    assert torch.isfinite(scores).all() and not torch.isnan(scores).any()
    _const(assigns[0, :, 0], 0)


@requires_cuda
@pytest.mark.parametrize("n_poses,n_high", [(1, 4), (350, 4)])
@pytest.mark.parametrize("case", ["cancellation", "flt_max_overflow"])
def test_cuda_annealer_fp64_delta_repros(n_poses, n_high, case):
    """FP64 per-edge delta evaluation and Metropolis acceptance avoid both FP32
    subtraction rounding ([2^25, -2^25] vs [1, 0]) and FP32 difference overflow
    ([FLT_MAX, -FLT_MAX] vs [-FLT_MAX, FLT_MAX/2]) on spec and batch kernels."""
    if case == "cancellation":
        big = float(2**25)
        entries, seeds, er, es = (
            [*_pairs(0, (2, big), (4, -big)), *_pair2(1, 2, 1.0)],
            [3, 1, 2],
            0,
            0.0,
        )
    else:
        fm = float(torch.finfo(torch.float32).max)
        entries = [*_pairs(0, (2, fm), (4, -fm)), *_pairs(1, (2, -fm), (4, fm / 2.0))]
        seeds, er, es = [4, 1, 2], 1, -fm / 2.0
    scores, assigns = _anneal_entries(
        _pad([2, 2, 2], n_poses), entries, n_traj=n_high, seeds=seeds
    )
    assert torch.isfinite(scores).all()
    _const(assigns[0, :, 0], er)
    _const(scores[0], es)


@requires_cuda
def test_cuda_batched_annealer_racecheck_repro():
    """350 poses with 1 active 4-residue pose and 4 high trajectories exercises
    the 64-thread batch kernel without WAR hazards on shared cur_rot."""
    edges = [(0, i, j) for i in range(4) for j in range(i + 1, 4)]
    g, exp = sparse_annealer_graph(_pad([2, 2, 2, 2], 350), edges, _CUDA, chunk_size=32)
    mx, arrays = _annealing_inputs(g)
    scores, assigns = _bridge.pack_anneal(mx, 32, 4, [*arrays, _seeds([7, 11, 13])])
    _sparse_opt(scores, assigns, exp)


@requires_cuda
@pytest.mark.parametrize("degree", [32, 33, 64, 65])
@pytest.mark.parametrize("same_chunk", [True, False])
def test_cuda_annealer_degree_boundaries(degree, same_chunk):
    """Edge-loop dispatch boundaries (deg 32/33/64/65, same/different chunk)
    must include the decisive interaction on the final edge."""
    n0, opt0 = (2, 1) if same_chunk else (33, 32)
    entries = [(0, r, r, 1000.0) for r in range(1, opt0)]
    for nb in range(1, degree + 1):
        nr = n0 + 2 * (nb - 1)
        ea, eb = (1.0, 1.0) if nb < degree else (10.0, -10.0)
        entries.extend(
            [(0, nr + 1, nr + 1, 5.0), *_pair2(0, nr, ea), *_pair2(opt0, nr, eb)]
        )
    scores, assigns = _anneal_entries(
        [[n0] + [2] * degree], entries, n_traj=4, seeds=[17, 19, 23]
    )
    _const(assigns[0, :, 0], opt0)
    assert torch.count_nonzero(assigns[0, :, 1:]).item() == 0
    _const(scores[0], float(degree - 1) - 10.0)


@requires_cuda
@pytest.mark.parametrize(
    ("counts", "expected_last"),
    [([[65535]], 65534), ([[65536]], 65535), ([[65537]], 65536), ([[65537, 2]], 65536)],
)
def test_cuda_annealer_rotamer_count_uint16_boundary(counts, expected_last):
    """Shared uint16 cache vs int32 global fallback around 65535/65536/65537
    rotamers must never truncate the optimal final rotamer index."""
    if len(counts[0]) == 1:
        entries, exp = [(0, expected_last, expected_last, -10.0)], -10.0
    else:
        nr = counts[0][0] + 1
        entries = [
            *_diag((expected_last, -5.0), (nr, -5.0)),
            (0, expected_last, nr, -10.0),
        ]
        exp = -20.0
    scores, assigns = _anneal_entries(counts, entries, n_traj=4, seeds=[29, 31, 37])
    _const(assigns[0, :, 0], expected_last)
    if len(counts[0]) == 2:
        _const(assigns[0, :, 1], 1)
    _const(scores[0], exp)


@requires_cuda
def test_cuda_annealer_reverse_offset_above_21bit_pack_limit():
    """Reverse chunk-offset indices >= 2^21 must disable 21-bit edge packing
    and evaluate exact pair energies without truncating the offset."""
    meta = graph_metadata([[2, 2]], _CUDA)
    idx, vals = _entries(
        [(0, 0, 2, 10.0), (0, 0, 3, 5.0), (0, 1, 2, 5.0), (0, 1, 3, -10.0)], _CUDA
    )
    mx, arrays = _annealing_inputs(_build_interaction_graph(False, 32, meta, idx, vals))
    pad, arrays = 1 << 21, list(arrays)
    nb_o, ch_o, e2b = arrays[8], arrays[9], arrays[11]
    pad_e2b = torch.cat([e2b, torch.full((4,), 100.0, dtype=e2b.dtype, device=_CUDA)])
    pad_co = torch.full((pad + ch_o.numel(),), -1, dtype=ch_o.dtype, device=_CUDA)
    pad_co[:2], pad_co[pad:] = e2b.numel(), ch_o
    arrays[8], arrays[9], arrays[11] = nb_o + pad, pad_co, pad_e2b
    scores, assigns = _bridge.pack_anneal(mx, 32, 4, [*arrays, _seeds([41, 43, 47])])
    _const(assigns[0], 1)
    _const(scores[0], -10.0)


@requires_cuda
def test_segmented_annealer_sort_preserves_tied_survivors():
    meta = graph_metadata([[4] * 5], _CUDA)
    idx, vals = score_entries(meta, [])
    mx, arrays = _annealing_inputs(
        _build_interaction_graph(False, 32, meta, idx, vals.zero_())
    )
    seeds = _seeds([4, 21, 60])

    def run(h):
        return _bridge.pack_anneal(mx, 32, h, [*arrays, seeds])[1]

    ref = run(128)
    assert ref.unique(dim=1).size(1) > 1 and torch.equal(
        run(3301)[:, : ref.size(1)], ref
    )


def test_topology_replay_snapshots_reused_index_buffer(torch_device):
    meta = graph_metadata([[3, 3, 3]], torch_device)
    idx, vals = score_entries(meta, [(0, 0, 1), (0, 1, 2)])
    idx[:, -1] = idx[:, -2]
    pages, visits = list(idx.split(9, dim=1)), []

    def gen(coords, *, topology_only, **kw):
        if not topology_only:
            yield None, idx, vals
            return
        visits.append(0)
        buf = torch.empty_like(pages[0])
        for p in pages:
            visits[-1] += 1
            buf.copy_(p)
            yield None, buf, vals[:0]
        buf[2, -1] = 8

    act = _build_streaming_interaction_graph(_scorer(gen), vals, 2, meta)
    assert visits == [3, 2]
    _graphs_eq(act, _build_interaction_graph(False, 2, meta, idx, vals))


def test_single_pose_parallel_accumulation_preserves_entry_order():
    meta = graph_metadata([[2, 1, 2, 1]], torch.device("cpu"))
    pairs = [(0, 0), (2, 0), (3, 0), (0, 3), (3, 5), (5, 2), (2, 5)]
    left, right = zip(*pairs, strict=True)
    i = torch.tensor([[0] * len(pairs), left, right], dtype=torch.int32)
    v = torch.tensor([1e8, 1.0, -1e8]).repeat_interleave(len(pairs))
    rep, prev = 2000, torch.get_num_threads()
    try:
        torch.set_num_threads(max(2, prev))
        act = _build_interaction_graph(
            False, 2, meta, i.repeat(1, 3 * rep), v.repeat(rep)
        )
    finally:
        torch.set_num_threads(prev)
    _graphs_eq(act, _build_interaction_graph(False, 2, meta, i.repeat(1, 3), v))
