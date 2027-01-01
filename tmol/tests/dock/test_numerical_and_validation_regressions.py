"""Regression tests for numerical stability and boundary input validation."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close

from tmol import pose_stack_from_file
from tmol.database import ParameterDatabase
from tmol.dock import GridBackend, _metal_context as _mc, ligand_dofs as _ld
from tmol.dock._diversity import ligand_heavy_atom_rms
from tmol.dock.ga import GASchedule
from tmol.dock.scoring_backend import ScoringBackend
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore._movable import movable_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose
from tmol_core.relax import fast_relax

_NAN, _INF = float("nan"), float("inf")
_INVALID_GA_KWARGS = [
    {k: v}
    for k, vals in (
        ("generations", (-1, True)),
        ("npool", (0, False)),
        ("pmut", (-0.1, 1.1, _NAN)),
        ("rmsdthreshold", (-0.5, _NAN, _INF)),
        ("maxiter", (-1,)),
        ("pack_outer_scale", (-0.1, _INF)),
        ("pack_inner_scale", (-1.0, _NAN)),
        ("ramp", ((), (0.1, _NAN))),
    )
    for v in vals
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ligand_heavy_atom_rms_identical_coords_and_nan_propagation(dtype):
    x = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    rms = ligand_heavy_atom_rms(x, x.detach())
    assert rms.item() == 0.0
    rms.backward()
    assert torch.isfinite(x.grad).all() and torch.all(x.grad == 0.0)

    # Distinct coordinates still produce exact positive RMS and finite non-zero grad.
    x2 = x.detach().clone().requires_grad_(True)
    rms2 = ligand_heavy_atom_rms(x2, x.detach() + 0.5)
    rms2.backward()
    ref = torch.tensor((3.0 * 0.25) ** 0.5, dtype=dtype)
    assert_close(rms2, ref, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(x2.grad).all()

    # NaN coordinates must propagate NaN rather than silently returning 0.
    bad = x.detach().clone()
    bad[0, 0] = _NAN
    assert torch.isnan(ligand_heavy_atom_rms(bad, x.detach())).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_coord_dihedrals_degenerate_bond_collinear_and_nan_propagation(dtype):
    def eval_dih(rows, grad=False):
        pts = torch.tensor(rows, dtype=dtype, requires_grad=grad)
        return pts, _ld._coord_dihedrals(pts[0:1], pts[1:2], pts[2:3], pts[3:4])

    for rows, exact_zero in (
        ([[1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]], True),
        ([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], False),
    ):
        pts, ang = eval_dih(rows, grad=True)
        assert torch.isfinite(ang).all() and (not exact_zero or ang.item() == 0.0)
        ang.sum().backward()
        assert torch.isfinite(pts.grad).all()
    _, ang_nan = eval_dih([[1, 0, 0], [_NAN, 0, 0], [0, 0, 0], [0, 1, 0]])
    assert torch.isnan(ang_nan).all()


@pytest.mark.parametrize("kwargs", _INVALID_GA_KWARGS)
def test_ga_schedule_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        GASchedule(**kwargs)


def test_ga_schedule_allows_zero_pack_outer_scale():
    assert GASchedule(pack_outer_scale=0.0).pack_outer == 1


@pytest.mark.parametrize("bad_repeats", [-1, True, 1.5])
def test_fast_relax_rejects_invalid_num_repeats(bad_repeats):
    ns = SimpleNamespace
    with pytest.raises(ValueError, match="num_repeats"):
        fast_relax(ns(), ns(), execution=ns(), num_repeats=bad_repeats)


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
    dofs = _ld.build_ligand_docking_dofs(pop, 0)
    sl = 0 if offset_kind == "scalar" else slice(None, 1)
    shared = replace(
        dofs, torsions=tuple(replace(t, offset=t.offset[sl]) for t in dofs.torsions)
    )
    assert _ld.select_docking_dofs(shared, [0, 0, 1, 1]).fold_forest.edges.shape[0] == 4
    expected = backend.minimize(pop, dofs, maxiter=1)
    actual = backend.for_ligand_block(0).minimize(pop, shared, maxiter=1)
    assert_close((actual.energies, actual.genes), (expected.energies, expected.genes))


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
    assert _mc._bridging_metal_pairs(pose, _mc._metal_blocks(pose)) is True
    chem = ParameterDatabase.get_default().chemical
    assert len(_mc.ligand_donor_patches(pose, 0, chem)) == 4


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
