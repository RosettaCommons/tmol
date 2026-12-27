"""Regression tests for numerical stability and boundary input validation."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from tmol import pose_stack_from_file
from tmol.database import ParameterDatabase
from tmol.dock import GridBackend
from tmol.dock._diversity import ligand_heavy_atom_rms
from tmol.dock._metal_context import (
    _bridging_metal_pairs,
    _metal_blocks,
    ligand_donor_patches,
)
from tmol.dock.ga import GASchedule
from tmol.dock.ligand_dofs import (
    _coord_dihedrals,
    build_ligand_docking_dofs,
    select_docking_dofs,
)
from tmol.dock.scoring_backend import ScoringBackend
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore._movable import movable_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose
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


@pytest.mark.parametrize("offset_kind", ["scalar", "singleton"])
def test_minimize_accepts_scalar_and_singleton_torsion_offsets(
    torch_device, offset_kind
):
    ref, db = load_target_pose(device=torch_device)
    block = find_ligand_block(ref)
    backend = GridBackend.from_pose_stack(
        ref, block, db, kin_dtype=ref.coords.dtype
    ).for_ligand_block(0)
    pop = repeat_pose_stack(movable_pose_stack(ref, block), 2)
    dofs = build_ligand_docking_dofs(pop, 0)
    shared_dofs = replace(
        dofs,
        torsions=tuple(
            replace(
                t,
                offset=t.offset[0] if offset_kind == "scalar" else t.offset[:1],
            )
            for t in dofs.torsions
        ),
    )

    selected = select_docking_dofs(shared_dofs, [0, 0, 1, 1])
    assert selected.fold_forest.edges.shape[0] == 4

    expected = backend.minimize(pop, dofs, maxiter=1)
    backend_shared = backend.for_ligand_block(0)
    actual = backend_shared.minimize(pop, shared_dofs, maxiter=1)
    torch.testing.assert_close(actual.energies, expected.energies)
    torch.testing.assert_close(actual.genes, expected.genes)


def test_bridging_metal_pairs_preserves_fp32_cutoff_precision():
    pdb = (
        "ATOM      1  N   GLY A   1      11.520   8.830  10.270  1.00 12.00           N\n"
        "ATOM      2  CA  GLY A   1      12.530  10.300  10.340  1.00 12.00           C\n"
        "ATOM      3  C   GLY A   1      14.140   9.960  10.560  1.00 12.00           C\n"
        "ATOM      4  O   GLY A   1      14.820   8.820  10.530  1.00 12.00           O\n"
        "TER\n"
        "HETATM    5 ZN    ZN B   2       0.000   0.000   0.000  1.00 12.00          ZN\n"
        "HETATM    6 ZN    ZN C   3       0.084   4.288   4.560  1.00 12.00          ZN\n"
        "END\n"
    )
    pose = pose_stack_from_file(
        pdb, "pdb", device=torch.device("cpu"), optimize_hydrogens=False
    )
    metals = _metal_blocks(pose)
    assert _bridging_metal_pairs(pose, metals) is True
    patches = ligand_donor_patches(pose, 0, ParameterDatabase.get_default().chemical)
    assert len(patches) == 4


def test_scoring_backend_default_rep_scale_is_noop_on_frozen_subclass():
    @dataclass(frozen=True)
    class _FrozenBackend(ScoringBackend):
        ligand_block: int = 0

        def score(self, pose_stack):
            return torch.zeros(pose_stack.n_poses)

        def minimize(
            self, pose_stack, docking_dofs, *, maxiter=None, initial_raw_dofs=None
        ):
            raise NotImplementedError

    backend = _FrozenBackend()
    with backend.rep_scale(0.5):
        assert backend.ligand_block == 0
