"""Tests for opt-in FP16, BF16, and FP8-E4M3 3D cubic B-spline grid storage."""

from __future__ import annotations

import pytest
import torch
from torch.testing import assert_close

from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tmol.score.gridscore import GridScorer, GridSet, build_grid, grid as _grid_mod
from tmol.score.gridscore.live_lk_ball import build_live_lk_ball_data
from tmol.score.gridscore.potentials import compiled as _compiled
from tmol.tests.ligand import complexes as _cplx

_COEFF_FIELDS = "fa_atr fa_rep fa_sol fa_elec lk_ball lk_ball_water lk_bridge".split()


def _scorer(grids, types, charges, device, **kw):
    return GridScorer(grids, types, charges, dtype=torch.float32, device=device, **kw)


@pytest.fixture(scope="module")
def cdk2_lk_grids_and_ligand():
    pose_stack, param_db = _cplx.load_target_pose()
    probe = _grid_mod.probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    grids = build_grid(
        pose_stack, probe, param_db, ligand_name3=LIGAND_RES_NAME, build_lk_ball=True
    )
    live_lk = build_live_lk_ball_data(
        pose_stack, _cplx.find_ligand_block(pose_stack), param_db
    )
    return grids, _cplx.ligand_scoring_inputs(pose_stack), live_lk


@pytest.mark.parametrize(
    "grid_dtype,expected_ratio,max_energy_err",
    (
        (torch.float16, 2.0, 5.0e-2),
        (torch.bfloat16, 2.0, 5.0e-1),
        (torch.float8_e4m3fn, 4.0, 5.0),
    ),
)
def test_low_precision_grid_scoring_and_gradients(
    cdk2_lk_grids_and_ligand, torch_device, grid_dtype, expected_ratio, max_energy_err
):
    cpu_grids, (base_coords, types, base_charges), live_lk = cdk2_lk_grids_and_ligand
    f32 = dict(device=torch_device, dtype=torch.float32)
    shifts = torch.tensor(
        [[0.0, 0.0, 0.0], [0.07, -0.09, 0.11], [-0.11, 0.06, -0.04]], **f32
    )
    poses = (base_coords.to(**f32).unsqueeze(0) + shifts.unsqueeze(1)).contiguous()
    charges = base_charges.to(**f32)
    lk = dict(live_lk_ball=live_lk, lk_ball_grid=True)

    ref = _scorer(cpu_grids, types, charges, torch_device, **lk)
    lp = _scorer(cpu_grids, types, charges, torch_device, grid_dtype=grid_dtype, **lk)
    for name in _COEFF_FIELDS:
        assert getattr(lp.grids, f"{name}_coeffs").dtype == grid_dtype
    if grid_dtype == torch.float8_e4m3fn:
        assert lp.grids.has_coeff_scales
    assert ref.grids.coeff_nbytes / lp.grids.coeff_nbytes > expected_ratio * 0.98

    ref_e, ref_g = ref.value_and_grad(poses)
    lp_e, lp_g = lp.value_and_grad(poses)
    assert lp_e.dtype == lp_g.dtype == torch.float32
    assert torch.isfinite(lp_e).all() and torch.isfinite(lp_g).all()
    assert float((lp_e - ref_e).abs().max()) < max_energy_err

    # grid_channels() uses the same quantized grids and matches atom-only score.
    atom_s = _scorer(cpu_grids, types, charges, torch_device, grid_dtype=grid_dtype)
    atom_e, _ = atom_s.value_and_grad(poses)
    chan_e = atom_s.grid_channels(poses).sum(dim=1)
    assert_close(atom_e, chan_e, rtol=1e-5, atol=1e-5)

    # Analytic gradient matches central finite differences of the low-precision surface.
    eps, probe = 1.0e-3, poses[:1]
    _, analytic_g = lp.value_and_grad(probe)
    for i in (0, min(5, probe.shape[1] - 1), probe.shape[1] - 1):
        for axis in range(3):
            plus, minus = probe.clone(), probe.clone()
            plus[0, i, axis] += eps
            minus[0, i, axis] -= eps
            fd = (lp.value_and_grad(plus)[0][0] - lp.value_and_grad(minus)[0][0]) / (
                2.0 * eps
            )
            assert_close(analytic_g[0, i, axis], fd, rtol=2.0e-2, atol=2.0e-2)


@pytest.mark.parametrize("grid_dtype", _grid_mod.LOW_PRECISION_GRID_DTYPES)
def test_low_precision_cpu_cuda_parity_and_serialization(
    cdk2_lk_grids_and_ligand, tmp_path, grid_dtype
):
    cpu_grids, (base_coords, types, base_charges), live_lk = cdk2_lk_grids_and_ligand
    quantized = cpu_grids.to("cpu", dtype=torch.float32, grid_dtype=grid_dtype)
    path = tmp_path / f"grids_{str(grid_dtype).split('.')[-1]}.pt"
    quantized.save(path)
    reloaded = GridSet.load(path)
    assert reloaded.fa_atr_coeffs.dtype == grid_dtype
    if grid_dtype == torch.float8_e4m3fn:
        assert reloaded.has_coeff_scales
        assert_close(reloaded.fa_atr_scales, quantized.fa_atr_scales)

    pose_cpu = base_coords.unsqueeze(0).to(device="cpu", dtype=torch.float32)
    charges_cpu = base_charges.to(device="cpu", dtype=torch.float32)
    lk = dict(live_lk_ball=live_lk, lk_ball_grid=True, grid_dtype=grid_dtype)
    cpu_e, cpu_g = _scorer(reloaded, types, charges_cpu, "cpu", **lk).value_and_grad(
        pose_cpu
    )

    # Also test direct interpolate_with_derivatives(_scaled) op.
    idx = reloaded.geometry.zero_based_index_from_cartesian(pose_cpu[0]).contiguous()
    gidx = torch.zeros(idx.shape[0], dtype=torch.int64)
    if reloaded.fa_atr_scales is not None:
        v_cpu, dv_cpu, _, _ = _compiled.interpolate_with_derivatives_scaled(
            reloaded.fa_atr_coeffs, reloaded.fa_atr_scales, idx, gidx, 0.0
        )
    else:
        v_cpu, dv_cpu, _, _ = _compiled.interpolate_with_derivatives(
            reloaded.fa_atr_coeffs, idx, gidx, 0.0
        )
    assert torch.isfinite(v_cpu).all() and torch.isfinite(dv_cpu).all()

    if torch.cuda.is_available():
        gpu_s = _scorer(reloaded, types, charges_cpu, "cuda", **lk)
        gpu_e, gpu_g = gpu_s.value_and_grad(pose_cpu.cuda())
        assert_close((gpu_e.cpu(), gpu_g.cpu()), (cpu_e, cpu_g), rtol=1e-5, atol=1e-5)


def test_low_precision_grid_dtype_validation(cdk2_lk_grids_and_ligand):
    cpu_grids, _, _ = cdk2_lk_grids_and_ligand
    with pytest.raises(ValueError, match="grid_dtype must be one of"):
        cpu_grids.to("cpu", dtype=torch.float32, grid_dtype=torch.int8)
    with pytest.raises(ValueError, match="requires float32 compute dtype"):
        cpu_grids.to("cpu", dtype=torch.float64, grid_dtype=torch.float16)


def test_fp8_all_encodings_match_decoded_grid(torch_device):
    channels = torch.arange(256, device=torch_device)
    bits = channels.to(torch.uint8).view(torch.float8_e4m3fn).reshape(256, 1, 1, 1)
    xyz = torch.zeros((256, 3), dtype=torch.float32, device=torch_device)
    sample = _compiled.interpolate_with_derivatives
    actual = sample(bits, xyz, channels, 0.0)
    expected = sample(bits.float(), xyz, channels, 0.0)
    assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("offset,nz", [(0, 8), (1, 8), (1, 5), (1, 2), (1, 1)])
def test_fp8_row_taps_match_decoded_grid(torch_device, offset, nz):
    # Odd rows and a one-byte storage offset force unaligned loads across mirror planes.
    raw = torch.arange(2 * 3 * 4 * nz + offset, device=torch_device)
    packed = ((raw % 37 - 18).float() / 64).to(torch.float8_e4m3fn)
    grids = packed[offset:].view(2, 3, 4, nz)
    z = torch.arange(-1, nz + 1, device=torch_device, dtype=torch.float32) + 0.25
    xyz = torch.stack((z.new_full(z.shape, 1.25), z.new_full(z.shape, 1.75), z), 1)
    channels = torch.arange(z.numel(), device=torch_device) % 2
    scales = torch.tensor([0.5, 2.0], device=torch_device)
    actual = _compiled.interpolate_with_derivatives_scaled(
        grids, scales, xyz, channels, 1.0
    )
    expected = _compiled.interpolate_with_derivatives(
        grids.float() * scales[:, None, None, None], xyz, channels, 1.0
    )
    assert_close(actual, expected, atol=0, rtol=0)
