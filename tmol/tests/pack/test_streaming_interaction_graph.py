import pytest
import torch

from tests.scientific.pack import graph_metadata, score_entries, staged_graph
from tmol.pack.compiled._compiled import _build_interaction_graph, _pack_anneal
from tmol.pack._pack_rotamers import _build_streaming_interaction_graph
from tmol.tests import requires_cuda


def annealer_inputs(graph, chunk_size):
    return (
        graph[0].item(),
        graph[1].to(torch.int32),
        graph[2].to(torch.int32),
        graph[3].to(torch.int32),
        graph[4].to(torch.int32),
        graph[5].to(torch.int32),
        graph[6].to(torch.int32),
        chunk_size,
        graph[11],
        graph[12],
        graph[13],
        graph[14],
        graph[10],
        graph[15],
        128,  # high-temperature trajectories; 320 low-temperature, 80 quenched
    )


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
    expected_scores, expected_assignments = _pack_anneal(*annealer_inputs(existing, 2))
    expected_rng_state = torch.cuda.get_rng_state()
    torch.manual_seed(520)
    actual_scores, actual_assignments = _pack_anneal(*annealer_inputs(streamed, 2))
    actual_rng_state = torch.cuda.get_rng_state()

    assert torch.equal(actual_scores, expected_scores)
    assert torch.equal(actual_assignments, expected_assignments)
    assert torch.equal(actual_rng_state, expected_rng_state)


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
    _pack_anneal(*inputs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    scores, assignments = _pack_anneal(*inputs)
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
@pytest.mark.parametrize(
    "side_stream", [False, True], ids=["current_stream", "side_stream"]
)
@pytest.mark.parametrize(
    "counts,edges",
    [
        (
            [[35, 17, 3, 2], [2, 33, 5, 0]],
            [(0, 0, 1), (0, 0, 3), (0, 1, 3), (0, 2, 3), (1, 0, 2), (1, 1, 2)],
        ),
        ([[2] * 8, [0] * 8], [(0, 0, 7), (0, 3, 5)]),
    ],
    ids=["full_order_larger", "lite_order_larger"],
)
def test_cuda_annealer_sparse_transposes_have_exact_minimum(
    chunk_size, side_stream, counts, edges
):
    # Unequal rotamer counts, row degrees and pose lengths exercise transposed
    # chunk offsets, including partial chunks and padded rows.
    device = torch.device("cuda")
    metadata = graph_metadata(counts, device)
    indices, values = score_entries(metadata, edges)
    graph = staged_graph(metadata, [(indices, values)], chunk_size)
    inputs = annealer_inputs(graph, chunk_size)
    torch.manual_seed(20261006)
    current_stream = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device) if side_stream else current_stream
    # Metadata and converted inputs were produced on the current stream.
    stream.wait_stream(current_stream)
    with torch.cuda.stream(stream):
        scores, assignments = _pack_anneal(*inputs)
    # Assertions consume outputs only after every annealing phase finishes.
    current_stream.wait_stream(stream)

    # score_entries increases every one- and two-body energy with either local
    # rotamer index. Full quenching must reach zero at every molten position.
    assert torch.count_nonzero(assignments).item() == 0
    expected = []
    for pose, pose_counts in enumerate(counts):
        energy = sum(
            0.5 + pose + block * 0.0625 for block, n in enumerate(pose_counts) if n
        )
        energy += sum(
            1.0 + pose + first * 0.25 + second * 0.125
            for edge_pose, first, second in edges
            if edge_pose == pose
        )
        expected.append(energy)
    assert torch.equal(scores, scores.new_tensor(expected)[:, None].expand_as(scores))
