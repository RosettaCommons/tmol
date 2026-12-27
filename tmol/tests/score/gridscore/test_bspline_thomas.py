"""Tests for O(N) mirror-boundary Thomas B-spline prefiltering and shared grid setup."""

import pytest
import torch

from tmol.dock.scoring_backend import GridBackend
from tmol.score.gridscore import grid as _grid_mod
from tmol.score.gridscore import live_lk_ball as _live_lk_mod
from tmol.score.gridscore.grid import (
    GridGeometry,
    GridSet,
    compute_cubic_bspline_coefficients,
)


def _dense_mirror_matrix(n: int, device: torch.device) -> torch.Tensor:
    if n == 1:
        return torch.ones((1, 1), dtype=torch.float64, device=device)
    m = torch.zeros((n, n), dtype=torch.float64, device=device)
    idx = torch.arange(n, device=device)
    m[idx, idx] = 4.0 / 6.0
    m[idx[:-1], idx[:-1] + 1] = 1.0 / 6.0
    m[idx[1:], idx[1:] - 1] = 1.0 / 6.0
    m[0, 1] *= 2.0
    m[-1, -2] *= 2.0
    return m


def _apply_mirror_interpolation(coeffs: torch.Tensor) -> torch.Tensor:
    out = coeffs.to(torch.float64)
    for axis in range(out.ndim - 3, out.ndim):
        n = out.shape[axis]
        mat = _dense_mirror_matrix(n, out.device)
        out = (out.movedim(axis, -1) @ mat.T).movedim(-1, axis)
    return out


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 1),
        (1, 2, 3),
        (2, 2, 2),
        (5, 7, 11),
        (4, 17, 19, 23),
        (2, 1, 3, 5, 197),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_thomas_bspline_inverts_mirror_system(shape, dtype, torch_device):
    gen = torch.Generator(device="cpu").manual_seed(123)
    values = torch.randn(shape, generator=gen, dtype=dtype).to(torch_device)
    snapshot = values.clone()
    coeffs = compute_cubic_bspline_coefficients(values)
    # Input tensor must not be mutated.
    torch.testing.assert_close(values, snapshot, atol=0.0, rtol=0.0)
    assert coeffs.data_ptr() != values.data_ptr()
    assert coeffs.dtype == dtype
    assert coeffs.device == values.device
    reconstructed = _apply_mirror_interpolation(coeffs)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        reconstructed, values.to(torch.float64), atol=tol, rtol=tol
    )


@pytest.mark.parametrize("index", [slice(None, None, 2), (slice(5),) * 3])
def test_thomas_strided_view_preserves_neighbors(index, torch_device):
    storage = torch.randn((10, 8, 7), device=torch_device, dtype=torch.float64)
    before = storage.clone()
    view = storage[index]
    assert not view.is_contiguous()
    coeffs = _grid_mod._solve_bspline_float64(view)
    torch.testing.assert_close(
        _apply_mirror_interpolation(coeffs), before[index], atol=1e-12, rtol=0
    )
    outside = torch.ones_like(storage, dtype=torch.bool)
    outside[index] = False
    torch.testing.assert_close(storage[outside], before[outside], atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_thomas_expanded_input(dtype, torch_device):
    values = torch.randn((1, 5, 7), device=torch_device, dtype=dtype).expand(6, -1, -1)
    before = values.double().clone()
    coeffs = _grid_mod._solve_bspline_float64(values)
    torch.testing.assert_close(
        _apply_mirror_interpolation(coeffs), before, atol=1e-12, rtol=0
    )


@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 8, 9)])
def test_thomas_without_triton(monkeypatch, shape, torch_device):
    monkeypatch.setattr(_grid_mod, "_has_triton_bspline", lambda: False)
    values = torch.randn(shape, device=torch_device, dtype=torch.float64)
    before = values.clone()
    coeffs = compute_cubic_bspline_coefficients(values)
    torch.testing.assert_close(values, before, atol=0, rtol=0)
    assert coeffs.data_ptr() != values.data_ptr()
    torch.testing.assert_close(
        _apply_mirror_interpolation(coeffs), before, atol=1e-12, rtol=0
    )


def test_gridset_batched_prefiltering_matches_individual(torch_device):
    gen = torch.Generator(device="cpu").manual_seed(7)
    n_types = 4
    dims = (9, 11, 13)
    fa_atr = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    fa_rep = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    fa_sol = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    fa_elec = torch.randn(dims, generator=gen, dtype=torch.float64).to(torch_device)
    lk_ball = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    lk_water = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    lk_bridge = torch.randn((n_types, *dims), generator=gen, dtype=torch.float64).to(
        torch_device
    )
    geom = GridGeometry(
        origin=torch.zeros(3, dtype=torch.float64, device=torch_device),
        dims=dims,
        voxel_spacing=0.5,
        ligand_com=torch.zeros(3, dtype=torch.float64, device=torch_device),
        max_radius=2.0,
    )
    gs = GridSet(
        geometry=geom,
        atom_type_names=tuple(f"T{i}" for i in range(n_types)),
        atom_type_indices=torch.arange(n_types, dtype=torch.int64, device=torch_device),
        fa_atr=fa_atr,
        fa_rep=fa_rep,
        fa_sol=fa_sol,
        fa_elec=fa_elec,
        lk_ball=lk_ball,
        lk_ball_water=lk_water,
        lk_bridge=lk_bridge,
        lk_ball_enabled=True,
        lk_bridge_enabled=True,
    )
    for name in (
        "fa_atr",
        "fa_rep",
        "fa_sol",
        "fa_elec",
        "lk_ball",
        "lk_ball_water",
        "lk_bridge",
    ):
        expected = compute_cubic_bspline_coefficients(getattr(gs, name))
        actual = getattr(gs, f"{name}_coeffs")
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)


def test_grid_backend_shares_reference_waters_across_grid_and_live(monkeypatch):
    from tests.scientific.ligand.interface import LIGAND_RES_NAME, load_complex
    from tmol_core.backend import get_backend

    pose, param_db = load_complex(get_backend("torch"), "cdk2", torch.device("cpu"))
    lig_block = [
        i
        for i in range(pose.max_n_blocks)
        if pose.block_type(0, i).name3 == LIGAND_RES_NAME
    ][0]

    calls = 0
    orig = _live_lk_mod._generate_reference_waters

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(_live_lk_mod, "_generate_reference_waters", counted)
    monkeypatch.setattr(_grid_mod, "_generate_reference_waters", counted)
    GridBackend.from_pose_stack(
        pose,
        lig_block,
        param_db,
        voxel_spacing=1.0,
        lk_ball_grid=True,
        grid_device="cpu",
    )
    assert calls == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("axis_len", [64, 200])
def test_bspline_cuda_graph_fallback_survives_many_lengths(monkeypatch, axis_len):
    monkeypatch.setattr(_grid_mod, "_has_triton_bspline", lambda: False)
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((1, 4, 4, axis_len), generator=gen, dtype=torch.float32).to(device)
    ref = compute_cubic_bspline_coefficients(x)

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _ = compute_cubic_bspline_coefficients(x)
    torch.cuda.synchronize(device)
    with torch.cuda.graph(graph, stream=stream):
        out = compute_cubic_bspline_coefficients(x)
    torch.cuda.synchronize(device)

    for length in range(201, 465):
        _ = _grid_mod._thomas_mirror_factors(length, device)
    for length in range(2, 193):
        _ = _grid_mod._mirror_spline_inverse_t(length, device)
    _junk = [
        torch.full((256,), 999.0, dtype=torch.float64, device=device) for _ in range(32)
    ]
    del _junk

    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
