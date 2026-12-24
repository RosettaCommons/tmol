"""Tests for opt-in FP16, BF16, and FP8-E4M3 3D cubic B-spline grid storage."""

from __future__ import annotations

import pytest
import torch

from tmol.score.gridscore import GridScorer, GridSet, build_grid
from tmol.score.gridscore.grid import (
    LOW_PRECISION_GRID_DTYPES,
    probe_atom_types_from_name3,
)
from tmol.score.gridscore.live_lk_ball import build_live_lk_ball_data
from tmol.score.gridscore.potentials.compiled import (
    interpolate_with_derivatives,
    interpolate_with_derivatives_scaled,
)
from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tmol.tests.ligand.complexes import (
    find_ligand_block,
    ligand_scoring_inputs,
    load_target_pose,
)


@pytest.fixture(scope="module")
def cdk2_lk_grids_and_ligand():
    pose_stack, param_db = load_target_pose()
    probe_names = probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    grids = build_grid(
        pose_stack,
        probe_names,
        param_db,
        ligand_name3=LIGAND_RES_NAME,
        build_lk_ball=True,
    )
    live_lk_ball = build_live_lk_ball_data(
        pose_stack, find_ligand_block(pose_stack), param_db
    )
    return grids, ligand_scoring_inputs(pose_stack), live_lk_ball


@pytest.mark.parametrize(
    "grid_dtype,expected_ratio,max_energy_err",
    (
        (torch.float16, 2.0, 5.0e-2),
        (torch.bfloat16, 2.0, 5.0e-1),
        (torch.float8_e4m3fn, 4.0, 5.0),
    ),
)
def test_low_precision_grid_scoring_and_gradients(
    cdk2_lk_grids_and_ligand,
    torch_device,
    grid_dtype,
    expected_ratio,
    max_energy_err,
):
    cpu_grids, (base_coords, atom_types, base_charges), live_lk_ball = (
        cdk2_lk_grids_and_ligand
    )
    coords = base_coords.to(device=torch_device, dtype=torch.float32)
    shifts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.07, -0.09, 0.11], [-0.11, 0.06, -0.04]],
        device=torch_device,
        dtype=torch.float32,
    )
    pose_coords = (coords.unsqueeze(0) + shifts.unsqueeze(1)).contiguous()
    charges = base_charges.to(device=torch_device, dtype=torch.float32)

    ref_scorer = GridScorer(
        cpu_grids,
        atom_types,
        charges,
        live_lk_ball=live_lk_ball,
        lk_ball_grid=True,
        dtype=torch.float32,
        device=torch_device,
    )
    lp_scorer = GridScorer(
        cpu_grids,
        atom_types,
        charges,
        live_lk_ball=live_lk_ball,
        lk_ball_grid=True,
        dtype=torch.float32,
        grid_dtype=grid_dtype,
        device=torch_device,
    )

    # Storage dtype and memory footprint checks.
    assert lp_scorer.grids.fa_atr_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.fa_rep_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.fa_sol_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.fa_elec_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.lk_ball_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.lk_ball_water_coeffs.dtype == grid_dtype
    assert lp_scorer.grids.lk_bridge_coeffs.dtype == grid_dtype
    if grid_dtype == torch.float8_e4m3fn:
        assert lp_scorer.grids.has_coeff_scales
    ratio = ref_scorer.grids.coeff_nbytes / lp_scorer.grids.coeff_nbytes
    assert ratio > expected_ratio * 0.98

    ref_e, ref_g = ref_scorer.value_and_grad(pose_coords)
    lp_e, lp_g = lp_scorer.value_and_grad(pose_coords)

    assert lp_e.dtype == torch.float32
    assert lp_g.dtype == torch.float32
    assert torch.isfinite(lp_e).all()
    assert torch.isfinite(lp_g).all()
    assert float((lp_e - ref_e).abs().max()) < max_energy_err

    # grid_channels() uses the same quantized grids and matches atom-only score.
    lp_atom_scorer = GridScorer(
        cpu_grids,
        atom_types,
        charges,
        dtype=torch.float32,
        grid_dtype=grid_dtype,
        device=torch_device,
    )
    atom_e, _ = lp_atom_scorer.value_and_grad(pose_coords)
    chan_e = lp_atom_scorer.grid_channels(pose_coords).sum(dim=1)
    torch.testing.assert_close(atom_e, chan_e, rtol=1.0e-5, atol=1.0e-5)

    # Analytic gradient of the low-precision spline must match central finite
    # differences of the exact same low-precision energy surface.
    eps = 1.0e-3
    probe_pose = pose_coords[:1]
    _, analytic_g = lp_scorer.value_and_grad(probe_pose)
    for atom_idx in (0, min(5, probe_pose.shape[1] - 1), probe_pose.shape[1] - 1):
        for axis in range(3):
            plus = probe_pose.clone()
            minus = probe_pose.clone()
            plus[0, atom_idx, axis] += eps
            minus[0, atom_idx, axis] -= eps
            e_plus, _ = lp_scorer.value_and_grad(plus)
            e_minus, _ = lp_scorer.value_and_grad(minus)
            fd = (e_plus[0] - e_minus[0]) / (2.0 * eps)
            torch.testing.assert_close(
                analytic_g[0, atom_idx, axis], fd, rtol=2.0e-2, atol=2.0e-2
            )


@pytest.mark.parametrize("grid_dtype", LOW_PRECISION_GRID_DTYPES)
def test_low_precision_cpu_cuda_parity_and_serialization(
    cdk2_lk_grids_and_ligand, tmp_path, grid_dtype
):
    cpu_grids, (base_coords, atom_types, base_charges), live_lk_ball = (
        cdk2_lk_grids_and_ligand
    )
    quantized = cpu_grids.to("cpu", dtype=torch.float32, grid_dtype=grid_dtype)
    path = tmp_path / f"grids_{str(grid_dtype).split('.')[-1]}.pt"
    quantized.save(path)
    reloaded = GridSet.load(path)
    assert reloaded.fa_atr_coeffs.dtype == grid_dtype
    if grid_dtype == torch.float8_e4m3fn:
        assert reloaded.has_coeff_scales
        torch.testing.assert_close(reloaded.fa_atr_scales, quantized.fa_atr_scales)

    pose_cpu = base_coords.unsqueeze(0).to(device="cpu", dtype=torch.float32)
    charges_cpu = base_charges.to(device="cpu", dtype=torch.float32)
    cpu_scorer = GridScorer(
        reloaded,
        atom_types,
        charges_cpu,
        live_lk_ball=live_lk_ball,
        lk_ball_grid=True,
        dtype=torch.float32,
        grid_dtype=grid_dtype,
        device="cpu",
    )
    cpu_e, cpu_g = cpu_scorer.value_and_grad(pose_cpu)

    # Also test direct interpolate_with_derivatives(_scaled) op.
    idx = reloaded.geometry.zero_based_index_from_cartesian(pose_cpu[0]).contiguous()
    gidx = torch.zeros(idx.shape[0], dtype=torch.int64)
    if reloaded.fa_atr_scales is not None:
        v_cpu, dv_cpu, _, _ = interpolate_with_derivatives_scaled(
            reloaded.fa_atr_coeffs, reloaded.fa_atr_scales, idx, gidx, 0.0
        )
    else:
        v_cpu, dv_cpu, _, _ = interpolate_with_derivatives(
            reloaded.fa_atr_coeffs, idx, gidx, 0.0
        )
    assert torch.isfinite(v_cpu).all() and torch.isfinite(dv_cpu).all()

    if torch.cuda.is_available():
        gpu_scorer = GridScorer(
            reloaded,
            atom_types,
            charges_cpu,
            live_lk_ball=live_lk_ball,
            lk_ball_grid=True,
            dtype=torch.float32,
            grid_dtype=grid_dtype,
            device="cuda",
        )
        gpu_e, gpu_g = gpu_scorer.value_and_grad(pose_cpu.cuda())
        torch.testing.assert_close(gpu_e.cpu(), cpu_e, rtol=1.0e-5, atol=1.0e-5)
        torch.testing.assert_close(gpu_g.cpu(), cpu_g, rtol=1.0e-5, atol=1.0e-5)


def test_low_precision_grid_dtype_validation(cdk2_lk_grids_and_ligand):
    cpu_grids, _, _ = cdk2_lk_grids_and_ligand
    with pytest.raises(ValueError, match="grid_dtype must be one of"):
        cpu_grids.to("cpu", dtype=torch.float32, grid_dtype=torch.int8)
    with pytest.raises(ValueError, match="requires float32 compute dtype"):
        cpu_grids.to("cpu", dtype=torch.float64, grid_dtype=torch.float16)


@pytest.mark.parametrize("offset,nz", [(0, 8), (1, 8), (1, 5), (1, 2), (1, 1)])
def test_fp8_row_taps_match_decoded_grid(torch_device, offset, nz):
    # Odd rows and a one-byte storage offset force unaligned loads. Sample
    # both mirror planes, interior runs, and a clamped point outside the grid.
    raw = torch.arange(2 * 3 * 4 * nz + offset, device=torch_device)
    packed = ((raw % 37 - 18).float() / 64).to(torch.float8_e4m3fn)
    grids = packed[offset:].view(2, 3, 4, nz)
    z = torch.arange(-1, nz + 1, device=torch_device, dtype=torch.float32) + 0.25
    xyz = torch.stack((z.new_full(z.shape, 1.25), z.new_full(z.shape, 1.75), z), 1)
    channels = torch.arange(z.numel(), device=torch_device) % 2
    scales = torch.tensor([0.5, 2.0], device=torch_device)
    actual = interpolate_with_derivatives_scaled(grids, scales, xyz, channels, 1.0)
    expected = interpolate_with_derivatives(
        grids.float() * scales[:, None, None, None], xyz, channels, 1.0
    )
    for low_precision, decoded in zip(actual, expected, strict=True):
        torch.testing.assert_close(low_precision, decoded, atol=0, rtol=0)
