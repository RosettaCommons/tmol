from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _annealing_inputs(graph):
    """Order retained indices, neighbor tables and energies for pack_anneal."""
    counts = (t.int() for t in graph[1:7])
    one_body, *neighbors, two_body = graph[10:]
    return graph[0].item(), (*counts, *neighbors, one_body, two_body)


def _build_interaction_graph(
    bump_check, chunk_size, layout, indices, values, n_unique=-1
):
    return _bridge.pack_build_ig(
        int(bump_check), int(chunk_size), [*layout, indices, values], int(n_unique)
    )


def _initialize_interaction_graph_topology(*args):
    return _bridge.pack_stream_ig(0, 0, list(args))


def _note_interaction_graph_topology(*args):
    return _bridge.pack_stream_ig(1, 0, list(args))


def _finalize_interaction_graph_topology(chunk_size, *args):
    return _bridge.pack_stream_ig(2, int(chunk_size), list(args))


def _note_interaction_graph_chunk_topology(chunk_size, *args):
    return _bridge.pack_stream_ig(3, int(chunk_size), list(args))


def _finalize_interaction_graph_chunk_topology(chunk_size, *args):
    return _bridge.pack_stream_ig(4, int(chunk_size), list(args))


def _accumulate_interaction_graph_entries(chunk_size, *args):
    return _bridge.pack_stream_ig(5, int(chunk_size), list(args))
