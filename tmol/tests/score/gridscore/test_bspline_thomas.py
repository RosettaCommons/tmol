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
    [(1, 1, 1), (1, 2, 3), (2, 2, 2), (5, 7, 11), (4, 17, 19, 23)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_thomas_bspline_inverts_mirror_system(shape, dtype, torch_device):
    gen = torch.Generator(device="cpu").manual_seed(123)
    values = torch.randn(shape, generator=gen, dtype=dtype).to(torch_device)
    snapshot = values.clone()
    coeffs = compute_cubic_bspline_coefficients(values)
    # Input tensor must not be mutated.
    torch.testing.assert_close(values, snapshot, atol=0.0, rtol=0.0)
    assert coeffs.dtype == dtype
    assert coeffs.device == values.device
    reconstructed = _apply_mirror_interpolation(coeffs)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        reconstructed, values.to(torch.float64), atol=tol, rtol=tol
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
