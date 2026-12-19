from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def _pack_anneal(max_n_rots, *rest):
    return _bridge.pack_anneal(
        int(max_n_rots), int(rest[6]), int(rest[13]), list(rest[:6]) + list(rest[7:13])
    )


def _validate_energies(n_rots, oneb, chunk_size, *rest):
    return _bridge.pack_validate_energies(int(chunk_size), [n_rots, oneb, *rest])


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
