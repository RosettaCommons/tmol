"""One prepared receptor-grid contract across array frontends."""

import numpy as np
import pytest

from tests.scientific.execution import both_backends


def _api(backend):
    if backend.framework == "jax":
        from tmol_jax.score.gridscore import grid, scorer
    else:
        from tmol.score.gridscore import grid, scorer
    return grid, scorer


def _grids(backend):
    grid, _ = _api(backend)
    dims = (4, 3, 5)
    origin = backend.array([0, 0, 0], np.float32)
    geometry = grid.GridGeometry(origin, dims, 0.5, origin, 1)
    rng = np.random.default_rng(2026)

    def values(n):
        return backend.array(rng.uniform(0.94, 1.06, n + dims), np.float32)

    return grid.GridSet(
        geometry,
        ("a", "b"),
        backend.array([1, 2], np.int32),
        values((2,)),
        values((2,)),
        values((2,)),
        values(()),
    )


def test_prefilter_and_interpolate(backend):
    grids = _grids(backend)
    _, scorer = _api(backend)
    nodes = np.indices(grids.geometry.dims).reshape(3, -1).T
    channels = backend.array(
        np.arange(len(nodes)) % 2, np.int32 if backend.framework == "jax" else np.int64
    )
    x = backend.array(nodes, np.float32)
    actual = scorer.interpolate_grid(grids.fa_atr_coeffs, x, channels)
    expected = backend.numpy(grids.fa_atr)[backend.numpy(channels), *nodes.T]
    np.testing.assert_allclose(backend.numpy(actual), expected, atol=1e-6)

    # The clamped value is constant outside. Only the penalty differentiates.
    def objective(coords):
        values, penalty = scorer.interpolate_grid(
            grids.fa_atr_coeffs, coords, channels[:1], True
        )
        return (values + 0.5 * penalty).sum()

    _, gradient = backend.scalar_value_and_grad(
        objective, backend.array([[-0.5, 1, 2]], np.float32)
    )
    np.testing.assert_allclose(gradient[0, 0], -25.0, atol=1e-6)


@pytest.mark.parametrize("storage", ("float32", "float16", "bfloat16", "float8_e4m3fn"))
def test_grid_scores_and_weighted_coordinate_gradients(backend, storage):
    grids = _grids(backend)
    _, scorer = _api(backend)
    dtype = getattr(backend.xp, storage)
    atom_map = backend.array(
        [1, 1], np.int32 if backend.framework == "jax" else np.int64
    )
    score = scorer.GridScorer(
        grids,
        ("b", "a"),
        backend.array([0.3, -0.5], np.float32),
        device=backend.device,
        grid_atoms=atom_map,
        grid_dtype=dtype,
    )
    coords = backend.array(
        [[[0, 0, 0], [0.7, 0.3, 1.3]], [[0, 0, 0], [-0.2, 0.1, 1.2]]], np.float32
    )
    weights = backend.array([2.0, -0.5], np.float32)
    energy, grad = score.value_and_grad(coords)

    def objective(x):
        return (score(x) * weights).sum()

    val, g = backend.scalar_value_and_grad(objective, coords)
    np.testing.assert_allclose(val, backend.numpy((energy * weights).sum()), atol=3e-5)
    np.testing.assert_allclose(
        g, backend.numpy(grad * weights[:, None, None]), atol=2e-5, rtol=2e-5
    )
    np.testing.assert_array_equal(g[:, 0], 0)
    # Both slots score the same atom. Both quadratic penalties must accumulate.
    np.testing.assert_allclose(g[1, 1, 0], 80.0, atol=1e-5)
    step = backend.array(
        [[[0, 0, 0], [1e-3, 0, 0]], [[0, 0, 0], [0, 0, 0]]], np.float32
    )
    fd = (objective(coords + step) - objective(coords - step)) / 0.002
    np.testing.assert_allclose(backend.numpy(fd), g[0, 1, 0], atol=0.01, rtol=0.01)


@pytest.mark.jax_only
def test_jax_grid_precision_and_inputs(backend):
    from tmol_jax.score.gridscore import GridScorer

    grids = _grids(backend)
    with pytest.raises(ValueError, match="absent"):
        GridScorer(grids, ("missing",), [1.0])
    with pytest.raises(TypeError, match="integer"):
        GridScorer(grids, ("a",), [1.0], grid_atoms=[0.1])
    with pytest.raises(OverflowError, match="int32"):
        GridScorer(grids, ("a",), [1.0], grid_atoms=[2**32])
    with backend.double_precision():
        with pytest.raises(ValueError, match="compact storage"):
            GridScorer(grids, ("a",), [0], dtype=np.float64, grid_dtype=np.float16)
        score = GridScorer(grids, ("a",), [0.0], dtype=np.float64)
        coords = backend.array([[[0.35, 0.41, 0.48]]], np.float64)
        y, grad = score.value_and_grad(coords)
        assert y.dtype == grad.dtype == np.float64
        assert np.isfinite(backend.numpy(grad)).all()
        with pytest.raises(TypeError, match="coordinates"):
            score(coords.astype(np.float32))


@pytest.mark.jax_only
def test_jax_rigid_receptor_screen(backend):
    from tests.scientific.ligand.interface import LIGAND_RES_NAME, load_complex
    from tmol_core.scoring.grid import ligand_grid_inputs
    from tmol_jax.dock import LigandAligner
    from tmol_jax.score.gridscore import GridScorer, build_grid
    from tmol_jax.score.gridscore.grid import probe_atom_types_from_name3

    pose, params = load_complex(backend.api(), "cdk2", backend.device)
    types = probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    grid = build_grid(
        pose, types, params, voxel_spacing=0.5, bbox_padding=2.0, device=backend.device
    )
    xyz, names, charges, heavy = ligand_grid_inputs(pose, params, LIGAND_RES_NAME)
    xyz = xyz.astype(np.float32)
    scorer = GridScorer(grid, names, charges, device=backend.device)
    translated = xyz + backend.array([[[0, 0, 0]], [[1, 0, -1]]], np.float32)
    jax = backend.module
    energy, grad = jax.jit(scorer.value_and_grad)(translated)
    derivative = jax.jit(jax.grad(lambda x: scorer(x).sum()))(translated)
    np.testing.assert_allclose(energy[0], -18.26793, atol=2e-4)
    assert energy[0] < energy[1]
    np.testing.assert_allclose(grad, derivative, atol=1e-5, rtol=1e-5)
    result = LigandAligner(
        n_candidates=32, score_batch_size=16, diversity_pool_size=16
    ).dock(xyz, scorer, heavy_atom_indices=heavy, n_placements=3)
    assert result.coordinates.shape == (3, len(names), 3)
    assert np.all(np.diff(result.energies) >= 0)
    np.testing.assert_allclose(
        result.energies, scorer(result.coordinates), atol=1e-4, rtol=1e-5
    )


@pytest.mark.parametrize("ensemble", [False, True])
def test_rigid_search_matches_numpy(backend, ensemble):
    from tmol_core.dock import LigandAligner

    if backend.framework == "jax":
        from tmol_jax.dock import LigandAligner as DeviceAligner
    else:
        from tmol.dock import LigandAligner as DeviceAligner

    xyz = np.array([[0, -1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    if ensemble:
        xyz = np.stack((xyz, 0.75 * xyz, 1.2 * xyz))
    options = dict(
        heavy_atom_indices=[0, 1],
        pocket_bounds=[[-1, -1, -1], [1, 1, 1]],
        n_placements=5,
        seed=17,
    )
    config = dict(
        n_candidates=37, diversity_pool_size=20, score_batch_size=8, cluster_rmsd=0.8
    )

    def score(poses):
        return (poses**2).sum(axis=(1, 2))

    expected = LigandAligner(**config).dock(xyz, score, **options)
    actual = DeviceAligner(**config).dock(
        backend.array(xyz, np.float32), score, **options
    )
    np.testing.assert_array_equal(
        backend.numpy(actual.candidate_indices), expected.candidate_indices
    )
    np.testing.assert_array_equal(
        backend.numpy(actual.conformer_indices), expected.conformer_indices
    )
    np.testing.assert_allclose(
        backend.numpy(actual.energies), expected.energies, atol=1e-5
    )
    np.testing.assert_allclose(
        backend.numpy(actual.coordinates), expected.coordinates, atol=1e-6
    )
    rescored = actual.rescore(lambda x: -score(x))
    np.testing.assert_array_equal(
        backend.numpy(rescored.candidate_indices), expected.candidate_indices[::-1]
    )


def test_exact_ligand_score_matches_full_complex(backend, api, device):
    from tests.scientific.ligand.interface import load_complex
    from tmol_core.pose.block_selection import repeat_pose_stack
    from tmol_core.scoring.grid import ligand_block_slice

    if backend.framework == "jax":
        from tmol_jax.dock import ExactLigandScorer
    else:
        from tmol.dock import ExactLigandScorer

    pose, database = load_complex(api, "cdk2", device)
    _, _, atoms = ligand_block_slice(pose, "LG1")
    if backend.framework == "torch":
        pose.coords.requires_grad_()
    exact = ExactLigandScorer(pose, database, n_placements=2, offload=False)
    if backend.framework == "torch":
        pose.coords = pose.coords.detach()
    batch = repeat_pose_stack(pose, 2)
    xyz = backend.numpy(batch.coords).copy()
    xyz[1, atoms] += [0.08, -0.05, 0.12]
    coords = backend.array(xyz)
    with pytest.raises(ValueError, match="frontend"):
        exact(xyz[:, atoms])
    sf = api.beta2016_score_function(database, device=device, offload=False)
    full = sf.render_whole_pose_scoring_module(batch)
    y, dy = api.score_and_grad(full, coords)
    ligand = coords[:, atoms]
    if backend.framework == "torch":
        assert not exact(ligand).requires_grad
    score = (
        backend.module.jit(exact.value_and_grad)
        if backend.framework == "jax"
        else exact.value_and_grad
    )
    energy, gradient = score(ligand)
    assert energy.device == gradient.device == coords.device
    np.testing.assert_allclose(
        backend.numpy(energy), backend.numpy(y), atol=0.005, rtol=1e-5
    )
    np.testing.assert_allclose(
        backend.numpy(gradient), backend.numpy(dy[:, atoms]), atol=0.005, rtol=1e-5
    )
    val, grad = backend.scalar_value_and_grad(lambda x: exact(x).sum(), ligand)
    np.testing.assert_allclose(val, backend.numpy(energy).sum(), atol=0.005, rtol=1e-5)
    np.testing.assert_allclose(grad, backend.numpy(gradient), atol=0.005, rtol=1e-5)


@pytest.mark.cross_backend
def test_cdk2_grid_agrees_on_torch_and_jax(request):
    torch, _, cpu, jax, _, device = both_backends(request.config.getoption("backend"))
    from tests.scientific.ligand.interface import LIGAND_RES_NAME, PLI_DATA_DIR
    from tmol.dock import LigandAligner
    from tmol_core.dock_conformers import conformers_from_pose
    from tmol_core.scoring.grid import ligand_grid_inputs
    from tmol.tests.ligand import complexes
    from tmol.score.gridscore import GridScorer, build_grid
    from tmol_jax.score.gridscore import build_grid as jax_build_grid
    from tmol_jax.score.gridscore import GridScorer as JaxGridScorer
    from tmol_jax.dock import LigandAligner as JaxAligner

    from tmol.score.gridscore.grid import probe_atom_types_from_name3

    pose, params = complexes.load_target_pose()
    types = probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    options = dict(ligand_name3=LIGAND_RES_NAME, voxel_spacing=0.5, bbox_padding=2.0)
    grid = build_grid(pose, types, params, device="cpu", **options)
    jgrid = jax_build_grid(pose, types, params, device=device, **options)
    for channel in ("fa_atr", "fa_rep", "fa_sol", "fa_elec"):
        np.testing.assert_allclose(
            getattr(jgrid, channel),
            getattr(grid, channel).numpy(),
            atol=1e-12,
            rtol=1e-12,
        )
    coords, names, charges = complexes.ligand_scoring_inputs(pose)
    poses = coords.float()[None] + torch.tensor(
        [[[0.0, 0.0, 0.0]], [[0.08, -0.05, 0.12]]]
    )
    with jax.default_device(device), jax.enable_x64():

        def array(x):
            return jax.device_put(x.numpy(), device)

        for storage in ("float32", "float16", "bfloat16", "float8_e4m3fn"):
            t = GridScorer(
                grid,
                names,
                charges,
                dtype=torch.float32,
                grid_dtype=getattr(torch, storage),
                device=cpu,
            )
            j = JaxGridScorer(
                jgrid,
                names,
                array(charges),
                grid_dtype=getattr(jax.numpy, storage),
                device=device,
            )
            expected = t.value_and_grad(poses.to(cpu))
            actual = jax.jit(j.value_and_grad)(array(poses))
            for value, reference in zip(actual, expected):
                np.testing.assert_allclose(
                    value, reference.cpu().numpy(), atol=2e-4, rtol=2e-5
                )
            if storage == "float32":
                _, _, _, heavy = ligand_grid_inputs(pose, params, LIGAND_RES_NAME)
                dock = dict(heavy_atom_indices=heavy, n_placements=5, seed=12)
                library = conformers_from_pose(
                    pose, PLI_DATA_DIR / "cdk2.lig.mol2", n_conformers=20
                )
                for ensemble in (False, True):
                    x, y = poses[0].to(cpu), array(poses[0])
                    if ensemble:
                        x, y = map(library.coordinates_like, (x, y))
                    expected = LigandAligner(n_candidates=128).dock(x, t, **dock)
                    actual = JaxAligner(n_candidates=128).dock(y, j, **dock)
                    np.testing.assert_array_equal(
                        actual.candidate_indices,
                        expected.candidate_indices.cpu().numpy(),
                    )
                    np.testing.assert_allclose(
                        actual.energies,
                        expected.energies.cpu().numpy(),
                        atol=1e-3,
                        rtol=2e-5,
                    )
