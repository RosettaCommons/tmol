import pytest
import torch

from tests.scientific.pack import (
    graph_metadata,
    score_entries,
    sparse_annealer_cases,
    sparse_annealer_graph,
    staged_graph,
)
from tmol.pack.compiled._compiled import (
    _annealing_inputs,
    _bridge,
    _build_interaction_graph,
)
from tmol.pack._pack_rotamers import _build_streaming_interaction_graph
from tmol.tests import requires_cuda


def annealer_inputs(graph, chunk_size):
    maximum, arrays = _annealing_inputs(graph)
    return maximum, chunk_size, 128, arrays


@requires_cuda
def test_streaming_graph_on_cuda_preserves_assignments_and_rng_advancement():
    device = torch.device("cuda")
    counts = [[3, 2, 2, 1]]
    edges = [(0, first, second) for first in range(4) for second in range(first + 1, 4)]
    metadata = graph_metadata(counts, device)
    indices, values = score_entries(metadata, edges, duplicate=True)
    split = indices.shape[1] // 2
    streamed = staged_graph(
        metadata,
        [(indices[:, :split], values[:split]), (indices[:, split:], values[split:])],
        chunk_size=2,
    )
    coalesced = torch.sparse_coo_tensor(
        indices.to(torch.int64),
        values,
        size=(1, int(metadata[0].sum()), int(metadata[0].sum())),
    ).coalesce()
    existing = _build_interaction_graph(
        False,
        2,
        metadata,
        coalesced.indices().to(torch.int32),
        coalesced.values(),
    )

    torch.manual_seed(520)
    expected_scores, expected_assignments = _bridge.pack_anneal(
        *annealer_inputs(existing, 2)
    )
    expected_rng_state = torch.cuda.get_rng_state()
    torch.manual_seed(520)
    actual_scores, actual_assignments = _bridge.pack_anneal(
        *annealer_inputs(streamed, 2)
    )
    actual_rng_state = torch.cuda.get_rng_state()

    assert torch.equal(actual_scores, expected_scores)
    assert torch.equal(actual_assignments, expected_assignments)
    assert torch.equal(actual_rng_state, expected_rng_state)


@requires_cuda
def test_captured_seeded_annealer_observes_changed_one_body_energies():
    device = torch.device("cuda")
    counts = [[17, 5, 13, 2]]
    metadata = graph_metadata(counts, device)
    indices, values = score_entries(metadata, [])
    graph = staged_graph(metadata, [(indices, values)], chunk_size=7)
    maximum, arrays = _annealing_inputs(graph)
    seeds = torch.tensor([41, 839, 107], dtype=torch.int64, device=device)
    inputs = [*arrays, seeds]

    def anneal(inputs):
        return _bridge.pack_anneal(maximum, 7, 8, inputs)

    _, before = anneal(inputs)
    assert torch.count_nonzero(before).item() == 0
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture):
        scores, choices = anneal(inputs)
    # Without edges, negating the increasing one-body scores moves every
    # block's unique minimum from its first rotamer to its last.
    inputs[10].neg_()
    expected_scores, expected_choices = anneal([x.clone() for x in inputs])
    capture.replay()
    last = torch.tensor(counts[0], device=device) - 1
    assert torch.equal(choices, last.expand_as(choices))
    assert torch.equal(choices, expected_choices)
    assert torch.equal(scores, expected_scores)


@requires_cuda
def test_large_single_pose_topology_has_exact_cpu_cuda_parity():
    """Produce identical graph storage across devices without a global hash."""
    counts = [[65] * 129]
    edges = [(0, 0, 128), (0, 64, 128)]
    graphs = []
    for device in (torch.device("cpu"), torch.device("cuda")):
        metadata = graph_metadata(counts, device)
        indices, values = score_entries(metadata, edges)
        graphs.append(staged_graph(metadata, [(indices, values)], chunk_size=32))

    for cpu_tensor, cuda_tensor in zip(*graphs):
        assert torch.equal(cpu_tensor, cuda_tensor.cpu())


@requires_cuda
@pytest.mark.parametrize("permute", [False, True])
def test_streamed_runs_across_chunks_and_page_boundaries(permute):
    # Include a fixed right block and adjacent molten blocks. Even with the
    # same left rotamer, a run cannot cross a block, chunk or page boundary.
    counts = [[3, 5, 1, 8], [2, 0, 4, 5]]
    edges = [(0, 0, j) for j in (1, 2, 3)] + [(1, 0, j) for j in (2, 3)]
    meta = graph_metadata(counts, torch.device("cpu"))
    indices, values = score_entries(meta, edges, duplicate=True)
    if permute:
        order = torch.randperm(len(values), generator=torch.Generator().manual_seed(19))
        indices, values = indices[:, order], values[order]
    graphs = []
    for device in ("cpu", "cuda"):
        pages = list(zip(indices.to(device).split(7, 1), values.to(device).split(7)))
        graphs.append(
            staged_graph(tuple(x.to(device) for x in meta), pages, chunk_size=3)
        )
    for cpu, cuda in zip(*graphs, strict=True):
        assert torch.equal(cuda.cpu(), cpu)


@requires_cuda
def test_streaming_graph_on_cuda_bounds_memory_by_one_layout():
    """Do not retain every large duplicate term layout across any pass."""
    device = torch.device("cuda")
    counts = [[2] * 129]
    metadata = graph_metadata(counts, device)
    edge_entries, edge_values = score_entries(
        metadata, [(0, block, block + 1) for block in range(128)]
    )
    repeats = 4000
    n_terms = 6
    layout_bytes = repeats * (
        edge_entries.numel() * edge_entries.element_size()
        + edge_values.numel() * edge_values.element_size()
    )

    class SyntheticScorer:
        def _iter_weighted_sparse_entries(
            self, coords, *, retain_shared_dispatch=True, topology_only=False
        ):
            assert not retain_shared_dispatch
            for term in range(n_terms):
                yield (
                    term,
                    edge_entries.repeat(1, repeats),
                    edge_values.repeat(repeats),
                )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    graph = _build_streaming_interaction_graph(
        SyntheticScorer(),
        torch.empty(0, device=device),
        32,
        metadata,
    )
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - allocated_before

    assert graph[15].numel() > 0
    assert peak_delta < 4 * layout_bytes


@requires_cuda
def test_cuda_streaming_accumulates_small_terms_before_final_rounding():
    """Cancellation must not erase terms that distinguish OptH assignments."""
    device = torch.device("cuda")
    metadata = graph_metadata([[2, 2, 1]], device)
    # Self, two-body, fixed-background, and molten/background contributions.
    indices = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 4, 1], [0, 2, 4, 4]],
        dtype=torch.int32,
        device=device,
    ).repeat(1, 32)

    class SyntheticScorer:
        def _iter_weighted_sparse_entries(self, coords, **kwargs):
            for term, value in enumerate((1e8, 1.0, -1e8)):
                yield term, indices, torch.full(
                    (indices.shape[1],), value, dtype=torch.float32, device=device
                )

    for _ in range(3):
        graph = _build_streaming_interaction_graph(
            SyntheticScorer(), torch.empty(0, device=device), 32, metadata
        )
        assert all(graph[i].dtype == torch.float32 for i in (9, 10, 15))
        torch.testing.assert_close(
            graph[9], torch.tensor([32.0], device=device), rtol=0, atol=0
        )
        torch.testing.assert_close(
            graph[10],
            torch.tensor([32.0, 32.0, 0.0, 0.0], device=device),
            rtol=0,
            atol=0,
        )
        nonzero = graph[15][graph[15] != 0]
        torch.testing.assert_close(
            nonzero, torch.tensor([32.0, 32.0], device=device), rtol=0, atol=0
        )


@requires_cuda
def test_cuda_annealer_reuses_order_workspace():
    """The two sequential quench order tables must not coexist in memory."""
    device = torch.device("cuda")
    counts = [[2, 2], [0, 0]]
    metadata = graph_metadata(counts, device)
    indices, values = score_entries(metadata, [])
    graph = staged_graph(metadata, [(indices, values)], chunk_size=32)
    inputs = list(annealer_inputs(graph, 32))

    # A loose capacity bound exposes scratch allocation without running tens
    # of thousands of rotamer proposals: annealing work uses per-pose counts.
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
    # Leave ample space for the small assignment tables and segmented sorts,
    # but not a second order table (over 10 MiB for this input).
    assert peak_delta < full_order_bytes + lite_order_bytes // 2
    assert torch.count_nonzero(assignments).item() == 0
    assert torch.isfinite(scores).all()


@requires_cuda
@pytest.mark.parametrize("chunk_size", [7, 16, 32])
@sparse_annealer_cases
def test_cuda_sparse_annealing_on_side_stream(chunk_size, counts, edges):
    device = torch.device("cuda")
    graph, expected = sparse_annealer_graph(counts, edges, device, chunk_size)
    inputs = annealer_inputs(graph, chunk_size)
    torch.manual_seed(20261006)
    current_stream = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    # Metadata and converted inputs were produced on the current stream.
    stream.wait_stream(current_stream)
    with torch.cuda.stream(stream):
        scores, assignments = _bridge.pack_anneal(*inputs)
    # Assertions consume outputs only after every annealing phase finishes.
    current_stream.wait_stream(stream)

    assert torch.count_nonzero(assignments).item() == 0
    assert torch.equal(scores, scores.new_tensor(expected)[:, None].expand_as(scores))


def test_pack_stream_ig_op5_negative_view_writeback_and_version(torch_device):
    """pack_stream_ig(5) writes back negated accumulators and bumps only writable versions."""
    counts = [[2, 2, 1]]
    chunk_size = 2
    metadata = graph_metadata(counts, torch_device)
    n_rots_for_block, rot_offset_for_block = metadata[2:4]
    block_ind_for_rot = metadata[-1]
    empty_indices = torch.empty((3, 0), dtype=torch.int32, device=torch_device)
    empty_values = torch.empty((0,), dtype=torch.float32, device=torch_device)
    base = list(
        _build_interaction_graph(
            False, chunk_size, metadata, empty_indices, empty_values
        )
    )
    # Self, two-body, fixed-background, and molten/background entries.
    indices = torch.tensor(
        [[0, 0, 0, 0], [0, 0, 4, 1], [0, 2, 4, 4]],
        dtype=torch.int32,
        device=torch_device,
    )
    values = torch.tensor(
        [1.5, -2.25, 3.5, 4.0], dtype=torch.float32, device=torch_device
    )

    block_adj, orig_to_molten = _bridge.pack_stream_ig(
        0, 0, [n_rots_for_block, base[4], empty_values]
    )
    _bridge.pack_stream_ig(
        1, 0, [block_ind_for_rot, orig_to_molten, block_adj, indices, values]
    )
    nb_row, nb_blk, nb_ch_off, nb_bs_off, chunk_adj = _bridge.pack_stream_ig(
        2, chunk_size, [base[4], block_adj, empty_values]
    )
    _bridge.pack_stream_ig(
        3,
        chunk_size,
        [
            rot_offset_for_block,
            block_ind_for_rot,
            orig_to_molten,
            base[4],
            nb_row,
            nb_blk,
            nb_bs_off,
            chunk_adj,
            indices,
            values,
        ],
    )
    nb_ch_off_custom = torch.full_like(nb_ch_off, 7)
    v_off_before = nb_ch_off_custom._version
    chunk_offsets, ref_e2 = _bridge.pack_stream_ig(
        4,
        chunk_size,
        [base[4], nb_row, nb_blk, nb_ch_off_custom, nb_bs_off, chunk_adj, empty_values],
    )
    assert nb_ch_off_custom._version == v_off_before + 1
    assert not torch.equal(nb_ch_off_custom, torch.full_like(nb_ch_off_custom, 7))
    nb_ch_off = nb_ch_off_custom

    # Negative-view writeback on nb_ch_off (slot 3) of pack_stream_ig(4).
    nb_ch_off_base = torch.full_like(nb_ch_off, -7)
    nb_ch_off_neg = nb_ch_off_base._neg_view()
    v_off_neg_before = nb_ch_off_neg._version
    chunk_offsets_neg, ref_e2_neg = _bridge.pack_stream_ig(
        4,
        chunk_size,
        [base[4], nb_row, nb_blk, nb_ch_off_neg, nb_bs_off, chunk_adj, empty_values],
    )
    assert nb_ch_off_neg._version == v_off_neg_before + 1
    assert torch.equal(nb_ch_off_neg, nb_ch_off)
    assert torch.equal(nb_ch_off_base, -nb_ch_off)
    assert torch.equal(chunk_offsets_neg, chunk_offsets)
    assert ref_e2_neg.shape == ref_e2.shape

    # Inference tensor in writable slot 3 of pack_stream_ig(4) must be rejected.
    with torch.inference_mode():
        nb_ch_off_inf = torch.full_like(nb_ch_off, 7)
    with pytest.raises(RuntimeError, match="inference tensor"):
        _bridge.pack_stream_ig(
            4,
            chunk_size,
            [
                base[4],
                nb_row,
                nb_blk,
                nb_ch_off_inf,
                nb_bs_off,
                chunk_adj,
                empty_values,
            ],
        )

    ref_bg = torch.zeros_like(base[9])
    ref_e1 = torch.zeros_like(base[10])
    common = [
        indices,
        values,
        block_ind_for_rot,
        orig_to_molten,
        rot_offset_for_block,
        base[7],
        base[4],
        base[5],
        nb_row,
        nb_blk,
        nb_ch_off,
        chunk_offsets,
    ]
    v_val_before = values._version
    v_ref_before = (ref_bg._version, ref_e1._version, ref_e2._version)
    out_ref = _bridge.pack_stream_ig(5, chunk_size, [*common, ref_bg, ref_e1, ref_e2])
    assert values._version == v_val_before
    assert (ref_bg._version, ref_e1._version, ref_e2._version) == tuple(
        v + 1 for v in v_ref_before
    )
    assert out_ref[0] is ref_bg and out_ref[1] is ref_e1 and out_ref[2] is ref_e2
    assert torch.count_nonzero(ref_bg).item() > 0
    assert torch.count_nonzero(ref_e1).item() > 0
    assert torch.count_nonzero(ref_e2).item() > 0

    # Negative-view writeback on all three accumulators (slots 12, 13, 14).
    base_bg = torch.zeros_like(ref_bg)
    base_e1 = torch.zeros_like(ref_e1)
    base_e2 = torch.zeros_like(ref_e2)
    neg_bg = base_bg._neg_view()
    neg_e1 = base_e1._neg_view()
    neg_e2 = base_e2._neg_view()
    v_neg_before = (neg_bg._version, neg_e1._version, neg_e2._version)
    out_neg = _bridge.pack_stream_ig(5, chunk_size, [*common, neg_bg, neg_e1, neg_e2])
    assert out_neg[0] is neg_bg and out_neg[1] is neg_e1 and out_neg[2] is neg_e2
    assert neg_bg._version == v_neg_before[0] + 1
    assert neg_e1._version == v_neg_before[1] + 1
    assert neg_e2._version == v_neg_before[2] + 1
    torch.testing.assert_close(neg_bg, ref_bg, atol=0, rtol=0)
    torch.testing.assert_close(neg_e1, ref_e1, atol=0, rtol=0)
    torch.testing.assert_close(neg_e2, ref_e2, atol=0, rtol=0)
    torch.testing.assert_close(base_bg, -ref_bg, atol=0, rtol=0)
    torch.testing.assert_close(base_e1, -ref_e1, atol=0, rtol=0)
    torch.testing.assert_close(base_e2, -ref_e2, atol=0, rtol=0)


@requires_cuda
@pytest.mark.parametrize("hub_degree", [16, 66])
@pytest.mark.parametrize("batched", [False, True], ids=["speculative", "batched"])
def test_cuda_annealer_hub_and_low_degree_bit_exact_with_captured_tile32(
    hub_degree, batched
):
    """Eager degree-aware dispatch must stay bit-exact with captured TileSize=32."""
    device = torch.device("cuda")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    n_histories = (4 * sm_count + 1) if batched else 8
    n_res = 67
    counts = [[4] * n_res]
    metadata = graph_metadata(counts, device)
    edges = [(0, 0, i) for i in range(1, hub_degree + 1)]
    if hub_degree == 16:
        edges.extend((0, i, i + 1) for i in range(1, n_res - 1))
    indices, _ = score_entries(metadata, edges)
    gen = torch.Generator().manual_seed(17)
    values = torch.randn(indices.size(1), generator=gen)
    values[: 4 * n_res] += (
        torch.randn(n_res, 1, generator=gen).expand(n_res, 4).reshape(-1) * 1e7
    )
    graph = staged_graph(metadata, [(indices, values.to(device))], chunk_size=16)
    maximum, arrays = _annealing_inputs(graph)
    seeds = torch.tensor([41, 839, 107], dtype=torch.int64, device=device)
    inputs = [*arrays, seeds]

    eager_scores, eager_assignments = _bridge.pack_anneal(
        maximum, 16, n_histories, inputs
    )

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        # Warm up workspace allocations before capturing the TileSize=32 path.
        _bridge.pack_anneal(maximum, 16, n_histories, inputs)
    torch.cuda.current_stream(device).wait_stream(stream)

    captured_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured_graph, stream=stream):
        captured_scores, captured_assignments = _bridge.pack_anneal(
            maximum, 16, n_histories, inputs
        )
    captured_graph.replay()
    torch.cuda.synchronize(device)

    assert torch.equal(eager_scores, captured_scores)
    assert torch.equal(eager_assignments, captured_assignments)


@requires_cuda
def test_cuda_annealer_batched_disables_res_cache_above_256_residues():
    """Batched annealing must disable the per-residue cache above 256 residues."""
    device = torch.device("cuda")
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    n_histories = 4 * sm_count + 1
    n_res = 257
    padded_res = 1025
    edges = [
        (0, min(i, (i + j) % n_res), max(i, (i + j) % n_res))
        for i in range(n_res)
        for j in (1, 2)
    ]
    seeds = torch.tensor([41, 839, 107], dtype=torch.int64, device=device)

    meta = graph_metadata([[4] * n_res], device)
    indices, _ = score_entries(meta, edges)
    gen = torch.Generator().manual_seed(6)
    values = torch.randn(indices.shape[1], generator=gen)
    values[4 * n_res :].view(-1, 4, 4).add_(
        10000.0 * torch.randn(len(edges), 1, 1, generator=gen)
    )
    max_rot, arrays = _annealing_inputs(
        staged_graph(meta, [(indices, values.to(device))], chunk_size=16)
    )
    assert arrays[3].shape[1] == n_res
    scores_257, assigns_257 = _bridge.pack_anneal(
        max_rot, 16, n_histories, [*arrays, seeds]
    )

    # A second pose with 1025 residues forces the uncached batched kernel while
    # keeping pose 0's interaction graph and RNG stream identical.
    padded_meta = graph_metadata(
        [[4] * n_res + [0] * (padded_res - n_res), [2] * padded_res], device
    )
    padded_indices, _ = score_entries(padded_meta, edges)
    padded_values = torch.zeros(padded_indices.shape[1], dtype=values.dtype)
    padded_values[: 4 * n_res] = values[: 4 * n_res]
    padded_values[4 * n_res + 2 * padded_res :] = values[4 * n_res :]
    padded_max_rot, padded_arrays = _annealing_inputs(
        staged_graph(
            padded_meta, [(padded_indices, padded_values.to(device))], chunk_size=16
        )
    )
    assert padded_arrays[3].shape[1] == padded_res
    scores_pad, assigns_pad = _bridge.pack_anneal(
        padded_max_rot, 16, n_histories, [*padded_arrays, seeds]
    )

    assert torch.equal(scores_257[0], scores_pad[0])
    assert torch.equal(assigns_257[0], assigns_pad[0, :, :n_res])
