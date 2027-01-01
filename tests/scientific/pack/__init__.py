"""Cross-check the production annealer against a fresh whole-pose score."""

import itertools

import cattr
import numpy as np
import pytest

from tmol_core.backend import get_backend
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.pack.task import PackerTask
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.runtime import backend_for_device, to_numpy

_PACKER_WEIGHTS = {
    **dict.fromkeys(
        "fa_ljatr fa_lk fa_elec hbond rama ref disulfide constraint".split(), 1.0
    ),
    **dict.fromkeys(
        "cart_lengths cart_angles cart_torsions cart_impropers cart_hxltorsions".split(),
        0.5,
    ),
    "fa_ljrep": 0.55,
    "lk_ball_iso": -0.38,
    "lk_ball": 0.92,
    "lk_bridge": -0.33,
    "lk_bridge_uncpl": -0.33,
    "dunbrack_rot": 0.76,
    "dunbrack_rotdev": 0.69,
    "dunbrack_semirot": 0.78,
    "omega": 0.48,
}


def residue_types(api, chemical, names):
    return [
        cattr.structure(cattr.unstructure(res), api.chemical.RefinedResidueType)
        for res in chemical.residues
        if res.name in names
    ]


def setup_pose_stack_and_task(poses, device, sampler):
    pose_stack = PoseStackBuilder.from_poses(poses, device=device)
    task = PackerTask(pose_stack)
    task.restrict_to_repacking()
    for conformer_sampler in (IncludeCurrentSampler(), sampler, FixedAAChiSampler()):
        task.add_conformer_sampler(conformer_sampler)
    return pose_stack, task


def get_packer_sfxn(default_database, device):
    api = get_backend()
    sfxn = api.ScoreFunction(param_db=default_database, device=device)
    for name, weight in _PACKER_WEIGHTS.items():
        sfxn.set_weight(getattr(api.ScoreType, name), weight)
    return sfxn


def packing_driver(backend):
    if backend.framework == "torch":
        from tmol.pack import _pack_rotamers as driver
    else:
        from tmol_jax.pack import packing as driver
    return driver


def pack_and_check_score(
    backend, pose, score, task, *, grouped=False, double_on_cuda=True, chunk_size=None
):
    """Observe the actual graph and winning trajectory without replaying the packer."""
    driver = packing_driver(backend)
    cuda = backend.requested_device == "cuda"

    def record(patch, name):
        run, results = getattr(driver, name), []

        def capture(*args, **kwargs):
            result = run(*args, **kwargs)
            results.append(result)
            return result

        patch.setattr(driver, name, capture)
        return results

    with pytest.MonkeyPatch.context() as patch:
        if chunk_size is not None:
            patch.setattr(
                driver, "interaction_graph_chunk_size", lambda kind: chunk_size
            )
        graph_fn, trial_fn = (
            ("_calculate_packer_energies", "_anneal_on")
            if backend.framework == "torch"
            else ("build_interaction_graph", "anneal_cuda" if cuda else "anneal_cpu")
        )
        graphs, trials = record(patch, graph_fn), record(patch, trial_fn)
        packed = backend.api().pack_rotamers(pose, score, task, seed=11)

    (graph,) = graphs
    ((energies, _),) = trials
    if backend.framework == "torch":
        tables, *_, collapse, background, _, _ = graph
        width = tables.chunk_size
    else:
        collapse = graph["retained"].get("group_collapse")
        background, width = graph["background"], graph["chunk_size"]
    if chunk_size is not None:
        assert width == chunk_size
    if grouped:
        assert collapse is not None, "the connected group must be folded together"
    best = energies[:, 0] + background
    with backend.double_precision():
        coords = packed.coords
        if cuda and double_on_cuda:
            coords = backend.xp.asarray(coords, dtype=backend.xp.float64)
            best = backend.xp.asarray(best, dtype=backend.xp.float64)
        actual = score.render_whole_pose_scoring_module(packed)(coords)
        backend.assert_close(best, actual, atol=1e-3, rtol=1e-5)
    return packed


def check_bump_filtered_pack(backend, pose, score, task, chunk_size=16):
    """Rescore the winning assignment in the original coordinate precision."""
    task.or_bump_check()
    pack_and_check_score(
        backend, pose, score, task, double_on_cuda=False, chunk_size=chunk_size
    )


def graph_metadata(counts, device):
    """Expand small per-block rotamer counts into the native graph layout."""
    from tmol_core.pack.conformer_merge import conformer_origin_prefixes

    runtime = backend_for_device(device)
    counts = np.asarray(counts, np.int64)
    poses, blocks = np.indices(counts.shape)
    flat = counts.ravel()
    layout = (
        *conformer_origin_prefixes(flat, counts.shape),
        np.repeat(poses, flat),
        np.repeat(blocks, flat).astype(np.int32),
    )
    return tuple(
        runtime.from_numpy(
            a, device=device, dtype=runtime.idx_dtype if a.dtype == np.int64 else None
        )
        for a in layout
    )


def score_entries(metadata, edges, *, duplicate=False):
    """Use exactly representable scores with the minimum at rotamer zero."""
    counts, offsets = map(to_numpy, metadata[2:4])
    entries, values = [], []
    for (p, b), n in np.ndenumerate(counts):
        for i in range(n):
            rot = offsets[p, b] + i
            entries.append((p, rot, rot))
            values.append(0.5 + p + b / 16 + i / 128)
    for p, a, b in edges:
        for i, j in itertools.product(range(counts[p, a]), range(counts[p, b])):
            entries.append((p, offsets[p, a] + i, offsets[p, b] + j))
            values.append(1.0 + p + a / 4 + b / 8 + i / 32 + j / 64)
    if duplicate and entries:
        entries.append(entries[0])
        values.append(2.0)
    device = metadata[0].device
    runtime = backend_for_device(device)
    idx = np.asarray(entries, np.int32).reshape(-1, 3).T.copy()
    val = np.asarray(values, np.float32)
    return runtime.from_numpy(idx, device=device), runtime.from_numpy(
        val, device=device
    )


def graph_execution(runtime):
    if runtime.name == "torch":
        from tmol.pack.compiled import _compiled

        return _compiled
    from tmol_jax.pack.graph import _GraphExecution

    return _GraphExecution()


def staged_graph(metadata, term_entries, chunk_size):
    from tmol_core.pack.streaming import build_streaming_interaction_graph

    device = metadata[0].device
    rt = backend_for_device(device)
    ex = graph_execution(rt)
    with rt.device_scope(device):
        graph = build_streaming_interaction_graph(
            lambda *, topology_only: ((None, i, v) for i, v in term_entries),
            metadata,
            chunk_size,
            rt.empty((3, 0), dtype=rt.dtype("int32"), device=device),
            rt.empty((0,), dtype=rt.dtype("float32"), device=device),
            ex,
        )
        return ex._finalize_wide(graph) if rt.name == "jax" else graph


sparse_annealer_cases = pytest.mark.parametrize(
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


def sparse_annealer_graph(counts, edges, device, chunk_size):
    """The energy increases with either local index, so rotamer zero is optimal."""
    metadata = graph_metadata(counts, device)
    graph = staged_graph(metadata, [score_entries(metadata, edges)], chunk_size)
    expected = [
        sum(0.5 + p + b * 0.0625 for b, n in enumerate(row) if n)
        + sum(1.0 + p + a * 0.25 + b * 0.125 for ep, a, b in edges if ep == p)
        for p, row in enumerate(counts)
    ]
    return graph, expected
