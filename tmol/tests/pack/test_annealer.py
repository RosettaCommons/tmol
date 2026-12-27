import pytest
import torch

from tests.scientific.pack import graph_metadata, score_entries, staged_graph
from tmol.pack.compiled._compiled import _annealing_inputs, _bridge
from tmol.tests import requires_cuda


@requires_cuda
@pytest.mark.parametrize("width", [16, 32])
def test_sparse_hot_trajectory_matches_zero_edge_padded_graph(width: int) -> None:
    """Padding the CSR with zero interactions must preserve every seeded finalist."""
    device = torch.device("cuda")
    n_res = 15
    metadata = graph_metadata([[4] * n_res], device)
    edges = [(0, i, i + 1) for i in range(n_res - 1)]
    indices, _ = score_entries(metadata, edges)
    values = torch.randn(indices.size(1), generator=torch.Generator().manual_seed(17))
    active = indices, values.to(device)
    # Both graphs qualify for the same tile size. Only the sparse one meets
    # the single-tile cooling threshold. All additional pair energies are zero.
    dense = [(0, i, j) for i in range(n_res) for j in range(i + 2, n_res)]
    extra_indices, extra_values = score_entries(metadata, dense)
    padding = extra_indices[:, 4 * n_res :], torch.zeros_like(extra_values[4 * n_res :])
    seeds = torch.tensor([41, 839, 107], device=device)

    def anneal(entries):
        graph = staged_graph(metadata, entries, chunk_size=width)
        maximum, arrays = _annealing_inputs(graph)
        return _bridge.pack_anneal(maximum, width, 8, [*arrays, seeds])

    sparse = anneal([active])
    padded = anneal([active, padding])
    assert all(torch.equal(x, y) for x, y in zip(sparse, padded, strict=True))
