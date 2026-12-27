"""Regression tests for zero-distance overlap, water Jacobians, and strided views."""

import attr
import pytest
import torch
import tmol
from tmol._load_ext import _load_bridge
from tmol.score._standard_terms import LKBallEnergyTerm, _lk_ball_args, _water_inputs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lk_ball_zero_distance_overlap_has_finite_gradients(torch_device, dtype):
    ps = tmol.extended_pose_stack_from_sequences(["ACDEF"], device=torch_device)
    coords = ps.coords.to(dtype=dtype).clone()
    coords[0, 30, :] = coords[0, 1, :]
    ps_clash = attr.evolve(ps, coords=coords)

    full = tmol.beta2016_score_function(device=torch_device)
    lk_sfxn = tmol.ScoreFunction(full.param_db, device=torch_device)
    for term_name in ("lk_ball", "lk_ball_iso", "lk_bridge", "lk_bridge_uncpl"):
        st = tmol.ScoreType[term_name]
        lk_sfxn.set_weight(st, full.get_weight(st))

    for sfxn in (lk_sfxn, full):
        scorer = sfxn.render_whole_pose_scoring_module(ps_clash)
        c = ps_clash.coords.clone().detach().requires_grad_(True)
        score = scorer(c)
        score.sum().backward()
        assert torch.isfinite(score).all()
        assert torch.isfinite(c.grad).all()

        vg = scorer.value_and_grad(ps_clash.coords.clone().detach())
        if vg is not None:
            vg_score, vg_grad = vg
            assert torch.isfinite(vg_score).all()
            assert torch.isfinite(vg_grad).all()


def test_beta2016_cart_min_separates_overlapping_nonbonded_atoms(torch_device):
    ps = tmol.extended_pose_stack_from_sequences(["ACDEF"], device=torch_device)
    coords = ps.coords.clone()
    coords[0, 30, :] = coords[0, 1, :]
    ps_clash = attr.evolve(ps, coords=coords)

    sfxn = tmol.beta2016_score_function(device=torch_device)
    relaxed = tmol.run_cart_min(ps_clash, sfxn, optimizer_kwargs={"max_iter": 10})
    max_move = float((relaxed.coords - ps_clash.coords).abs().max().item())
    pair_dist = float(
        torch.linalg.norm(relaxed.coords[0, 30, :] - relaxed.coords[0, 1, :]).item()
    )
    assert torch.isfinite(relaxed.coords).all()
    assert max_move > 0.0
    assert pair_dist > 0.0


def test_build_don_water_zero_distance_preserves_translation_jacobian():
    from .potentials._compiled import BuildDonorWater

    eye = torch.eye(3, dtype=torch.float64)
    zeros = torch.zeros((3, 3), dtype=torch.float64)
    jac_d = torch.empty((3, 3), dtype=torch.float64)
    jac_h = torch.empty((3, 3), dtype=torch.float64)

    for axis in range(3):
        d = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64, requires_grad=True)
        h = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64, requires_grad=True)
        w = BuildDonorWater.apply(d, h, 2.65)
        torch.testing.assert_close(w, d)
        w[axis].backward()
        assert torch.isfinite(d.grad).all()
        assert torch.isfinite(h.grad).all()
        jac_d[axis] = d.grad
        jac_h[axis] = h.grad

    torch.testing.assert_close(jac_d, eye)
    torch.testing.assert_close(jac_h, zeros)
    torch.testing.assert_close(jac_d + jac_h, eye)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lk_ball_strided_water_coords_matches_contiguous(ubq_pdb, torch_device, dtype):
    pose = tmol.pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=6, optimize_hydrogens=False
    )
    full = tmol.beta2016_score_function(device=torch_device)
    sfxn = tmol.ScoreFunction(full.param_db, device=torch_device)
    sfxn.set_weight(tmol.ScoreType.lk_ball, 1.0)
    term = sfxn.render_whole_pose_scoring_module(pose).term_modules[0]

    coords = pose.coords.detach().reshape(-1, 3).to(dtype).requires_grad_(True)
    common = (coords, *term.common_parameters)
    params = [
        q.to(dtype) if isinstance(q, torch.Tensor) and q.is_floating_point() else q
        for q in term.term_parameters
    ]
    op = _load_bridge()
    with torch.no_grad():
        waters = op.water_gen(common[0], _water_inputs(common, params, params[29]))
        strided = waters.repeat_interleave(2, dim=0)[::2]
    assert not strided.is_contiguous()

    def eval_with(w_in):
        w = w_in.detach().requires_grad_(True)
        energy, _ = LKBallEnergyTerm._score_ops.pose(
            *_lk_ball_args(common, params, False),
            term._empty_block_neighbors,
            waters=w,
            water_meta=(),
            split_pairs=params[30],
        )
        dx, dw = torch.autograd.grad(energy.sum(), (coords, w))
        return energy, dx, dw

    e_strided, dx_strided, dw_strided = eval_with(strided)
    e_contig, dx_contig, dw_contig = eval_with(strided.contiguous())
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(e_strided, e_contig, rtol=tol, atol=tol)
    torch.testing.assert_close(dx_strided, dx_contig, rtol=tol, atol=tol)
    torch.testing.assert_close(dw_strided, dw_contig, rtol=tol, atol=tol)
