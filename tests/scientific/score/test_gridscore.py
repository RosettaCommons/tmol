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


@pytest.mark.cross_backend
def test_cdk2_grid_agrees_on_torch_and_jax(request):
    torch, _, cpu, jax, _, device = both_backends(request.config.getoption("backend"))
    from tests.scientific.ligand.interface import LIGAND_RES_NAME
    from tmol.tests.ligand import complexes
    from tmol.score.gridscore import GridScorer, build_grid
    from tmol_jax.score.gridscore import GridGeometry, GridSet
    from tmol_jax.score.gridscore import GridScorer as JaxGridScorer

    pose, params = complexes.load_target_pose()
    # Build identical raw grids once. Each frontend prepares the coefficients.
    from tmol.score.gridscore.grid import probe_atom_types_from_name3

    types = probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    grid = build_grid(
        pose,
        types,
        params,
        ligand_name3=LIGAND_RES_NAME,
        voxel_spacing=0.5,
        bbox_padding=2.0,
    )
    coords, names, charges = complexes.ligand_scoring_inputs(pose)
    poses = coords.float()[None] + torch.tensor(
        [[[0.0, 0.0, 0.0]], [[0.08, -0.05, 0.12]]]
    )
    with jax.default_device(device), jax.enable_x64():

        def array(x):
            return jax.device_put(x.numpy(), device)

        geometry = grid.geometry
        jgrid = GridSet(
            GridGeometry(
                array(geometry.origin),
                geometry.dims,
                geometry.voxel_spacing,
                array(geometry.ligand_com),
                geometry.max_radius,
            ),
            grid.atom_type_names,
            array(grid.atom_type_indices),
            *(
                array(getattr(grid, name))
                for name in ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
            ),
        )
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
