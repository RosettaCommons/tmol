"""Regression tests for energy-only GridScorer fast paths, native B-spline prefilter, and build_grid."""

from __future__ import annotations

import pytest
import torch
from torch.testing import assert_close

from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tmol import beta2016_score_function
from tmol.dock.scoring_backend import GridBackend
from tmol.score.gridscore import GridScorer, build_grid
from tmol.score.gridscore.grid import (
    LJLK_GRID_TYPE_FIELDS,
    compute_cubic_bspline_coefficients,
    compute_receptor_grids,
    probe_atom_types_from_name3,
)
from tmol.score.gridscore.live_hbond import _live_hbond_energy_op, _live_hbond_op
from tmol.score.gridscore.live_lk_ball import _live_lk_ball_energy_op, _live_lk_ball_op
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_coordinates,
    ligand_scoring_inputs,
    load_target_pose,
)


def _dense_mirror_matrix(n: int, device: torch.device) -> torch.Tensor:
    if n == 1:
        return torch.ones((1, 1), dtype=torch.float64, device=device)
    mat = torch.zeros((n, n), dtype=torch.float64, device=device)
    idx = torch.arange(n, device=device)
    mat[idx, idx] = 4.0 / 6.0
    mat[idx[:-1], idx[:-1] + 1] = mat[idx[1:], idx[1:] - 1] = 1.0 / 6.0
    mat[0, 1], mat[-1, -2] = mat[0, 1] * 2.0, mat[-1, -2] * 2.0
    return mat


def _apply_mirror_interpolation(coeffs: torch.Tensor) -> torch.Tensor:
    out = coeffs.to(torch.float64)
    for axis in range(out.ndim - 3, out.ndim):
        mat = _dense_mirror_matrix(out.shape[axis], out.device)
        out = (out.movedim(axis, -1) @ mat.T).movedim(-1, axis)
    return out


@pytest.fixture(scope="module")
def cdk2_fixture():
    pose, param_db = load_target_pose()
    lig_block = find_ligand_block(pose)
    lig_coords = ligand_coordinates(pose, lig_block)
    cpu = torch.device("cpu")
    sfxn = beta2016_score_function(param_db=param_db, device=cpu)
    backends = {
        lkb: GridBackend.from_pose_stack(
            pose,
            lig_block,
            param_db,
            score_function=sfxn,
            grid_device=cpu,
            lk_ball_grid=lkb,
            metal_context=False,
        )
        for lkb in (False, True)
    }
    _, atom_types, charges = ligand_scoring_inputs(pose)
    return (
        pose,
        param_db,
        sfxn,
        lig_coords,
        atom_types,
        charges,
        backends,
    )


@pytest.mark.parametrize(
    "lk_ball_grid,dtype,grid_dtype",
    [
        (False, torch.float32, None),
        (True, torch.float32, None),
        (False, torch.float64, None),
        (True, torch.float64, None),
        (False, torch.float32, torch.float16),
        (True, torch.float32, torch.bfloat16),
        (True, torch.float32, torch.float8_e4m3fn),
    ],
)
def test_grid_scorer_energy_only_matches_value_and_grad(
    cdk2_fixture, torch_device, lk_ball_grid, dtype, grid_dtype
):
    _, _, _, x0, atom_types, charges, backends = cdk2_fixture
    backend = backends[lk_ball_grid]
    base = backend._scorer(torch_device, dtype)
    scorer = (
        base
        if grid_dtype is None
        else GridScorer(
            backend.grids,
            atom_types,
            charges.to(device=torch_device, dtype=dtype),
            live_hbond=base.live_hbond,
            live_lk_ball=base.live_lk_ball,
            live_ligand_intra=base.live_ligand_intra,
            lk_ball_grid=lk_ball_grid,
            dtype=dtype,
            grid_dtype=grid_dtype,
            device=torch_device,
        )
    )

    gen = torch.Generator(device="cpu").manual_seed(17)
    noise = torch.randn((8, x0.shape[1], 3), generator=gen, dtype=dtype) * 0.2
    coords = (
        (x0.to(device="cpu", dtype=dtype).repeat(8, 1, 1) + noise)
        .to(device=torch_device)
        .contiguous()
    )

    atol, rtol = (
        (1e-4, 1e-5)
        if grid_dtype is not None
        else (1e-5, 1e-6) if dtype == torch.float32 else (1e-11, 1e-12)
    )
    with torch.no_grad():
        e_only = scorer(coords)
        e_vg, g_vg = scorer.value_and_grad(coords)
        assert_close(e_only, e_vg, atol=atol, rtol=rtol)
        for live, e_op, vg_op in (
            (scorer.live_hbond, _live_hbond_energy_op, _live_hbond_op),
            (scorer.live_lk_ball, _live_lk_ball_energy_op, _live_lk_ball_op),
        ):
            if live is not None:
                e_val = e_op(live, coords)
                vg_e, _ = vg_op(live, coords)
                assert_close(e_val, vg_e, atol=atol, rtol=rtol)

    coords_req = coords.clone().requires_grad_(True)
    e_ag = scorer(coords_req)
    e_ag.sum().backward()
    gtol = 1e-4 if dtype == torch.float32 else 1e-10
    assert_close(e_ag.detach(), e_vg, atol=atol, rtol=rtol)
    assert_close(coords_req.grad, g_vg, atol=gtol, rtol=gtol)


@pytest.mark.parametrize("shape", [(2, 14, 15, 16), (3, 17, 15, 1), (1, 32, 2, 15)])
def test_native_bspline_prefilter_fixed_point_boundaries(shape, torch_device):
    gen = torch.Generator(device="cpu").manual_seed(314)
    values = torch.randn(shape, generator=gen, dtype=torch.float64).to(torch_device)
    got = _apply_mirror_interpolation(compute_cubic_bspline_coefficients(values))
    assert_close(got, values, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("build_lk_ball", [False, True])
def test_build_grid_cuda_matches_cpu(cdk2_fixture, build_lk_ball):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pose, param_db, sfxn, _, _, _, _ = cdk2_fixture
    probes = probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    kw = dict(
        score_function=sfxn, ligand_name3=LIGAND_RES_NAME, build_lk_ball=build_lk_ball
    )
    g_cpu, g_cuda = (
        build_grid(pose, probes, param_db, device=torch.device(d), **kw)
        for d in ("cpu", "cuda")
    )
    bases = ("fa_atr", "fa_rep", "fa_sol", "fa_elec") + (
        ("lk_ball", "lk_ball_water", "lk_bridge") if build_lk_ball else ()
    )
    for base in bases:
        for suf in ("", "_coeffs"):
            name = f"{base}{suf}"
            assert_close(
                getattr(g_cuda, name).cpu(),
                getattr(g_cpu, name),
                atol=1e-11,
                rtol=1e-11,
            )


def test_compute_receptor_grids_all_atoms_culled(torch_device):
    def f64(vals):
        return torch.tensor(vals, dtype=torch.float64)

    def i64(vals):
        return torch.tensor(vals, dtype=torch.int64)

    grids = compute_receptor_grids(
        f64([[100.0, 100.0, 100.0], [110.0, 110.0, 110.0]]),
        i64([0, 0]),
        f64([0.5, -0.5]),
        i64([0]),
        f64([0.0, 0.0, 0.0]),
        (4, 4, 4),
        0.5,
        torch.zeros((1, len(LJLK_GRID_TYPE_FIELDS)), dtype=torch.float64),
        f64([[6.0, 4.5, 0.6, 1.0, 1.0]]),
        f64([80.0, 1.0, 0.4, 1.45, 5.5]),
        device=torch_device,
    )
    for grid, expected in zip(grids, (0.0, 1.0, 0.0, 0.0), strict=True):
        assert torch.all(grid == expected)
