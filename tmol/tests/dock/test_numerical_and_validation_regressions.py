"""Regression tests for numerical stability and boundary input validation."""

from types import SimpleNamespace

import pytest
import torch

from tmol.dock._diversity import ligand_heavy_atom_rms
from tmol.dock.ga import GASchedule
from tmol.dock.ligand_dofs import _coord_dihedrals
from tmol_core.relax import fast_relax


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ligand_heavy_atom_rms_identical_coords_and_nan_propagation(dtype):
    x = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    rms = ligand_heavy_atom_rms(x, x.detach())
    assert rms.item() == 0.0
    rms.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.all(x.grad == 0.0)

    # Distinct coordinates still produce exact positive RMS and finite non-zero grad.
    y = x.detach() + 0.5
    x2 = x.detach().clone().requires_grad_(True)
    rms2 = ligand_heavy_atom_rms(x2, y)
    rms2.backward()
    torch.testing.assert_close(
        rms2, torch.tensor((3.0 * 0.25) ** 0.5, dtype=dtype), atol=1e-6, rtol=1e-6
    )
    assert torch.isfinite(x2.grad).all()

    # NaN coordinates must propagate NaN rather than silently returning 0.
    bad = x.detach().clone()
    bad[0, 0] = float("nan")
    assert torch.isnan(ligand_heavy_atom_rms(bad, x.detach())).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_coord_dihedrals_degenerate_bond_collinear_and_nan_propagation(dtype):
    pts_zero_bond = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=dtype,
        requires_grad=True,
    )
    ang = _coord_dihedrals(
        pts_zero_bond[0:1],
        pts_zero_bond[1:2],
        pts_zero_bond[2:3],
        pts_zero_bond[3:4],
    )
    assert torch.isfinite(ang).all()
    assert ang.item() == 0.0
    ang.sum().backward()
    assert torch.isfinite(pts_zero_bond.grad).all()

    pts_collinear = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=dtype,
        requires_grad=True,
    )
    ang2 = _coord_dihedrals(
        pts_collinear[0:1],
        pts_collinear[1:2],
        pts_collinear[2:3],
        pts_collinear[3:4],
    )
    assert torch.isfinite(ang2).all()
    ang2.sum().backward()
    assert torch.isfinite(pts_collinear.grad).all()

    pts_nan = torch.tensor(
        [[1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=dtype,
    )
    assert torch.isnan(
        _coord_dihedrals(pts_nan[0:1], pts_nan[1:2], pts_nan[2:3], pts_nan[3:4])
    ).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generations": -1},
        {"generations": True},
        {"npool": 0},
        {"npool": False},
        {"pmut": -0.1},
        {"pmut": 1.1},
        {"pmut": float("nan")},
        {"rmsdthreshold": -0.5},
        {"rmsdthreshold": float("nan")},
        {"rmsdthreshold": float("inf")},
        {"maxiter": -1},
        {"pack_outer_scale": -0.1},
        {"pack_outer_scale": float("inf")},
        {"pack_inner_scale": -1.0},
        {"pack_inner_scale": float("nan")},
        {"ramp": ()},
        {"ramp": (0.1, float("nan"))},
    ],
)
def test_ga_schedule_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        GASchedule(**kwargs)


def test_ga_schedule_allows_zero_pack_outer_scale():
    sched = GASchedule(pack_outer_scale=0.0)
    assert sched.pack_outer == 1


@pytest.mark.parametrize("bad_repeats", [-1, True, 1.5])
def test_fast_relax_rejects_invalid_num_repeats(bad_repeats):
    with pytest.raises(ValueError, match="num_repeats"):
        fast_relax(
            SimpleNamespace(),
            SimpleNamespace(),
            execution=SimpleNamespace(),
            num_repeats=bad_repeats,
        )
