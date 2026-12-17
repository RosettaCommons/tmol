"""Time construction, scoring and hydrogen placement with either frontend."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.scientific.score import pdb_pose
from tmol_core.runtime import to_numpy

_BUILD = pytest.mark.benchmark(group="setup_pose_stack_from_canonical_form")
_SCORE = pytest.mark.benchmark(group="setup_pose_stack_from_canonical_form_and_score")


def _benchmark_build(benchmark, backend, pdb, n_poses=1, *, score=False):
    fields, context = backend.canonical_pdb_input(pdb)
    if n_poses > 1:
        # Broadcast per-residue fields. These inputs have no explicit bonds.
        shape = fields["res_types"].shape
        for key, value in fields.items():
            if value is not None and value.shape[:2] == shape:
                xp = np if isinstance(value, np.ndarray) else backend.xp
                fields[key] = xp.broadcast_to(value, (n_poses, *value.shape[1:]))
    if score:
        sfxn = backend.api().beta2016_score_function(device=backend.device)

    def run():
        pose = backend.canonical_pose(fields, context)
        result = (
            sfxn.render_whole_pose_scoring_module(pose)(pose.coords)
            if score
            else pose.coords
        )
        backend.synchronize(result)
        return result

    run()
    result = benchmark(run)
    assert result.shape[0] == n_poses
    if score:
        assert result.ndim == 1
        assert np.isfinite(to_numpy(result)).all()


@_BUILD
def test_build_pose_stack_from_canonical_form_ubq_benchmark(
    benchmark, backend, ubq_pdb
):
    _benchmark_build(benchmark, backend, ubq_pdb)


@_BUILD
def test_build_pose_stack_from_canonical_form_pert_benchmark(
    benchmark, backend, pertuzumab_pdb
):
    _benchmark_build(benchmark, backend, pertuzumab_pdb)


@_SCORE
def test_build_and_score_ubq_benchmark(benchmark, backend, ubq_pdb):
    _benchmark_build(benchmark, backend, ubq_pdb, score=True)


@pytest.mark.parametrize("n_poses", ["01", "03", "10"])
@_BUILD
def test_build_pose_stack_from_canonical_form_pertuzumab_benchmark(
    benchmark, backend, pertuzumab_pdb, n_poses
):
    _benchmark_build(benchmark, backend, pertuzumab_pdb, int(n_poses))


@pytest.mark.parametrize("n_poses", ["01", "03", "10", "30"])
@_SCORE
def test_build_and_score_pertuzumab_benchmark(
    benchmark, backend, pertuzumab_pdb, n_poses
):
    _benchmark_build(benchmark, backend, pertuzumab_pdb, int(n_poses), score=True)


_HYDROGENS = {
    "build_only": dict(optimize_hydrogens=False),
    "pack": dict(optimize_hydrogens=True, optH_minimize=False),
    "pack_min": dict(optimize_hydrogens=True, optH_minimize=True),
}


@pytest.mark.parametrize("n_poses", [1, 10])
@pytest.mark.parametrize("hydrogens", list(_HYDROGENS))
@pytest.mark.benchmark(group="load_with_optH")
def test_load_with_optH_benchmark(
    benchmark, biotite_1ubq, backend, api, device, n_poses, hydrogens
):
    """Time loading ubiquitin, its hydrogens optimized or not.

    The timed call is the whole load from an AtomArray(Stack): build context,
    pose construction, and hydrogen placement. Device work completes before the
    timed call returns. The resulting energy (mean per pose) and, on Torch CUDA, the
    peak memory of one untimed load are recorded in extra_info, so the
    variants can be compared on cost and result together.
    """
    structure = biotite_1ubq
    if n_poses > 1:
        structure = struc.stack([biotite_1ubq] * n_poses)
    options = dict(packer_seed=0, **_HYDROGENS[hydrogens])

    def run():
        if backend.framework == "torch":
            backend.module.manual_seed(0)
        pose = api.pose_stack_from_atom_array(structure, device=device, **options)
        backend.synchronize(pose.coords)
        return pose

    backend.record_benchmark_resources(benchmark, run)
    pose = benchmark.pedantic(run, rounds=5, iterations=1, warmup_rounds=1)

    assert pose.n_poses == n_poses
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    sfxn = api.beta2016_score_function(device=device)
    energy = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)
    benchmark.extra_info["mean_energy"] = float(energy.mean())
    benchmark.extra_info["n_poses"] = n_poses
    assert np.isfinite(to_numpy(energy)).all()


@pytest.mark.parametrize("n_poses", ["001", "003", "010", "030", "100"])
@pytest.mark.benchmark(group="pose_stack_construction_from_seq")
def test_pose_construction_from_sequence(
    benchmark, backend, api, n_poses, ubiquitin, pbt
):
    from tmol_core.chemical.restypes import _three2one

    pose = ubiquitin()
    types = pose.packed_block_types.active_block_types
    seq = [_three2one(types[i].name3) for i in pose.block_type_ind[0].tolist()]
    sequences = [seq] * int(n_poses)
    lengths = [[len(seq)]] * int(n_poses)

    def construct():
        result = api.PoseStackBuilder.from_block_type_names(pbt, sequences, lengths)
        backend.synchronize(result.coords)
        return result

    assert benchmark(construct).block_type_ind.shape == (int(n_poses), len(seq))


@pytest.mark.parametrize("n_poses", [1, 3, 10])
@pytest.mark.parametrize(
    "optimize_hydrogens", [False, True], ids=["rotamers_only", "with_optH"]
)
@pytest.mark.benchmark(group="build_missing_sidechains")
def test_build_missing_sidechains_benchmark(
    benchmark,
    ubq_pdb,
    backend,
    api,
    device,
    complete_sidechains,
    completion_inputs,
    n_poses,
    optimize_hydrogens,
):
    """Time one synchronized rebuild per round, excluding coordinate and RNG reset."""
    pose = pdb_pose(backend, ubq_pdb)
    stack = api.PoseStackBuilder.from_poses([pose] * n_poses, device=device)
    start = backend.array(to_numpy(stack.coords).copy())
    missing = np.zeros(stack.block_type_ind.shape, bool)
    missing[:, 40:60] = True
    missing = backend.array(missing)

    def setup():
        if backend.framework == "torch":
            backend.module.manual_seed(0)
            stack.coords.copy_(start)
        backend.synchronize(stack.coords)

    def run():
        result = complete_sidechains(
            stack, *completion_inputs, missing, optimize=optimize_hydrogens
        )
        backend.synchronize(result.coords)
        return result

    result = benchmark.pedantic(
        run, setup=setup, rounds=5, iterations=1, warmup_rounds=1
    )
    assert result.n_poses == n_poses
    assert np.isfinite(to_numpy(result.coords)[to_numpy(result.real_atoms)]).all()
