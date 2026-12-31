"""Complete graph construction must budget observed contacts, even before pruning."""

import json
from contextlib import contextmanager
import sys

import numpy as np
import psutil
import pytest
import torch

from tests.scientific.pack import graph_metadata, score_entries, staged_graph
from tmol.pack.compiled._compiled import (
    _annealing_inputs,
    _bridge,
    _build_interaction_graph,
)


@contextmanager
def _limit_large_workspace():
    # On a regression, the first allocation at B=46340 alone is 8 GiB.
    # Keep such a failure local to the test instead of invoking Linux's OOM killer.
    if sys.platform != "linux":
        yield
        return
    process = psutil.Process()
    soft, hard = process.rlimit(psutil.RLIMIT_AS)
    ceiling = process.memory_info().vms + 2**30
    limit = ceiling if soft == -1 else min(soft, ceiling)
    process.rlimit(psutil.RLIMIT_AS, (limit, hard))
    try:
        yield
    finally:
        process.rlimit(psutil.RLIMIT_AS, (soft, hard))


@pytest.mark.parametrize("blocks", [46340, 46341, 69120])
def test_large_bump_bounds(blocks):
    counts = np.ones((1, blocks), np.int64)
    counts[0, [0, -1]] = 2
    layout = graph_metadata(counts, torch.device("cpu"))
    last = blocks
    # A fixed neighbor removes the second alternative of the first block.
    # Its surviving contact with the last block must fold into one-body.
    inds = torch.tensor([[0, 0, 0], [2, last + 1, 0], [1, 0, 0]], dtype=torch.int32)
    values = torch.tensor([6.0, -2.0, 1.0])
    with _limit_large_workspace():
        graph = _build_interaction_graph(True, 2, layout, inds, values)
    expected_fixed = torch.arange(1, blocks + 1, dtype=graph[7].dtype)
    expected_fixed[0], expected_fixed[-1] = 0, -1
    assert torch.equal(graph[7][0], expected_fixed)
    assert graph[8].tolist() == [last, last + 1]
    assert graph[9].tolist() == [1.0]
    assert graph[10].tolist() == [0.0, -2.0]
    assert graph[11].tolist() == [0, 0]


def test_5000_molten_blocks_sparse_allocation(tmp_path):
    blocks = 5000
    layout = graph_metadata([[2] * blocks], torch.device("cpu"))
    inds = torch.tensor([[0], [2 * blocks - 1], [0]], dtype=torch.int32)
    # Profile individual ATen allocations. RSS can miss a regressed bitset
    # whenever libc happens to reuse pages held from an earlier test.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as prof:
        graph = _build_interaction_graph(False, 2, layout, inds, torch.ones(1))
    assert graph[11].tolist() == [0] + [1] * (blocks - 1) + [2]
    assert graph[12].tolist() == [blocks - 1, 0]
    assert graph[15].tolist() == [0, 1, 0, 0, 0, 0, 1, 0]
    trace = tmp_path / "memory.json"
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    allocations = [e["args"]["Bytes"] for e in events if e.get("name") == "[memory]"]
    assert max(allocations) < 1024 * 1024


def _anneal(graph):
    maximum, arrays = _annealing_inputs(graph)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(6809)
        return _bridge.pack_anneal(maximum, 2, 8, arrays)


@pytest.mark.parametrize("case", ["mixed", "nan", "all_clash", "singleton", "empty"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparse_bump_matches_dense_reference(case, dtype, torch_device):
    # Adding empty physical blocks crosses the bump budget without changing
    # any rotamer indices, chunk shapes, seed draws, or energy inputs.
    counts = [[3, 3, 1, 0], [2, 0, 3, 1]]
    entries = [
        (0, 3, 0, -1),
        (1, 8, 9, 2),
        (0, 2, 2, 7),
        (0, 5, 0, -1),
        (0, 0, 0, 6),
        (1, 10, 12, -3),
        (0, 6, 6, 1),
        (0, 1, 6, 2),
    ]
    tail = [(0, 0, 3, -1), (0, 2, 2, 1), (1, 12, 10, 1)]
    if case == "all_clash":
        counts = [[3, 3]]
        entries = [(0, b, a, 7.0) for b in range(3, 6) for a in range(3)]
        tail = []
    elif case == "nan":
        # First row: both partners are NaN (infeasible). Second row: one
        # observed NaN and an implicit zero (feasible). Third row: no edge.
        counts = [[3, 2]]
        entries = [(0, a, b, float("nan")) for a, b in [(0, 3), (1, 3), (0, 4)]]
        tail = []
    elif case in ("empty", "singleton"):
        counts = [[1 if case == "singleton" else 2]]
        entries, tail = [], []
    obs = entries + tail
    idx = (
        torch.tensor([x[:3] for x in obs], dtype=torch.int32, device=torch_device)
        .reshape(-1, 3)
        .T
    )
    val = torch.tensor([x[3] for x in obs], dtype=dtype, device=torch_device)

    def build(pad):
        layout = graph_metadata([r + [0] * pad for r in counts], torch_device)
        return _build_interaction_graph(
            True, 2, layout, idx, val, n_unique=len(entries)
        )

    dense, sparse = build(0), list(build(500))
    assert torch.all(sparse[7][:, len(counts[0]) :] == -1)
    sparse[7] = sparse[7][:, : len(counts[0])]
    for actual, expected in zip(sparse, dense, strict=True):
        assert torch.equal(
            actual.contiguous().view(torch.uint8),
            expected.contiguous().view(torch.uint8),
        )
    if case == "mixed" and dtype == torch.float32 and torch_device.type == "cpu":
        assert all(
            torch.equal(a, b)
            for a, b in zip(_anneal(sparse), _anneal(dense), strict=True)
        )


def test_sparse_complete_matches_dense_staged_graph(torch_device):
    # Both poses have edges whose local IDs coincide. One pose also has
    # padded blocks. Use the independent bitset builder on the same input.
    width = 1025
    counts = [[3, 1] + [2] * width, [3, 1, 2, 2] + [0] * (width - 2)]
    layout = graph_metadata(counts, torch_device)
    edges = [(0, 0, j) for j in (1, 2, 130, width + 1)] + [(1, 0, 3), (1, 2, 3)]
    idx, val = score_entries(layout, edges, duplicate=True)
    order = torch.randperm(len(val), generator=torch.Generator().manual_seed(29))
    idx, val = idx[:, order], val[order]
    actual = _build_interaction_graph(False, 2, layout, idx, val)
    expected = staged_graph(layout, [(idx, val)], chunk_size=2)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    if torch_device.type == "cpu":
        assert all(
            torch.equal(a, b)
            for a, b in zip(_anneal(actual), _anneal(expected), strict=True)
        )
