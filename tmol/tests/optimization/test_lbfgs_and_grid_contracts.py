"""CPU contracts for LBFGS_Armijo, mirror B-spline prefiltering, GridScorer intra packing, and ExactBackend."""

from __future__ import annotations

import pytest
import torch
from torch.testing import assert_close

from tmol.dock import ExactBackend, GridBackend
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore.grid import _mirror_spline_inverse_t, _solve_bspline_float64
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose


def _param(vals, dtype=torch.float64):
    return torch.nn.Parameter(torch.tensor(vals, dtype=dtype))


def test_lbfgs_armijo_param_validation_lifecycle_state_dict_and_segments(capsys):
    f64, f32, i64 = torch.float64, torch.float32, torch.int64
    x = _param([3.0, -2.0, 1.5])
    opt0 = LBFGS_Armijo([x])
    with pytest.raises(ValueError, match="per-parameter options"):
        opt0.add_param_group({"params": [x]})
    opt0.param_groups.clear()
    with pytest.raises(TypeError, match="param_group must be a dict"):
        opt0.add_param_group("not-a-dict")  # type: ignore[arg-type]

    extra, non_leaf = torch.nn.Parameter(torch.zeros(1)), x * 2.0
    for exc, match, params in (
        (TypeError, "ordered collection", [{"params": {x}}]),
        (ValueError, "exactly one parameter tensor", [x, extra]),
        (TypeError, r"must be \(name, Tensor\) pairs", [(123, x)]),
        (TypeError, "must be a Tensor", ["not-a-tensor"]),
        (ValueError, "non-leaf Tensor", [non_leaf]),
    ):
        with pytest.raises(exc, match=match):
            LBFGS_Armijo(params)  # type: ignore[arg-type]

    target_opt = torch.tensor([1.0, 2.0, -1.0], dtype=f64)
    p = _param([4.0, -3.0, 2.0])
    opt = LBFGS_Armijo([("coords", p)], max_iter=2, history_size=4, verbose=True)
    assert opt.param_groups[0]["param_names"] == ["coords"]

    def make_closure(optimizer, param):
        def _closure():
            optimizer.zero_grad(set_to_none=False)
            loss = (param - target_opt).square().sum()
            loss.backward()
            return loss

        return _closure

    closure = make_closure(opt, p)
    p.grad = (p * 2.0).clone()
    opt.zero_grad(set_to_none=False)
    assert p.grad is not None and float(p.grad.abs().sum()) == 0.0
    opt.step(closure)
    assert capsys.readouterr().out != ""

    saved_state = opt.state_dict()
    p_res = torch.nn.Parameter(p.detach().clone())
    opt_res = LBFGS_Armijo([("coords", p_res)], max_iter=10, history_size=4)
    opt_res.load_state_dict(saved_state)
    assert opt_res.state[p_res]["n_iter"] == opt.state[p]["n_iter"]
    opt_res.step(make_closure(opt_res, p_res))
    assert_close(p_res.detach(), target_opt, atol=1e-4, rtol=1e-4)

    opt.reset()
    opt.release()
    assert opt.state[p]["n_iter"] == 0
    opt.param_groups[0]["max_iter"] = 10
    initial_loss = opt.step(closure)
    assert float(initial_loss.detach()) > 0.0
    assert float((p.detach() - target_opt).square().sum()) < 1e-8
    assert_close(p.detach(), target_opt, atol=1e-4, rtol=1e-4)

    seg_p = _param([2.0, -1.0, 3.0, 4.0, -2.0], dtype=f32)
    seg_ids = torch.tensor([0, 0, 1, 1, 1], dtype=i64)
    target = torch.tensor([0.5, -0.5, 1.0, -1.0, 0.0], dtype=f32)
    bad_ids = torch.zeros(2, dtype=i64)
    with pytest.raises(AssertionError, match="one entry per parameter"):
        LBFGS_Armijo([seg_p], segment_ids=bad_ids)

    seg_opt = LBFGS_Armijo(
        [seg_p],
        max_iter=15,
        history_size=4,
        segment_ids=seg_ids,
        fixed_iterations=True,
        value_only_line_search=True,
    )

    def _seg_losses():
        diff2 = (seg_p - target).square()
        return torch.stack([diff2[:2].sum(), diff2[2:].sum()])

    def seg_val_only():
        with torch.no_grad():
            return _seg_losses()

    def seg_closure():
        seg_opt.zero_grad()
        per_seg = _seg_losses()
        per_seg.sum().backward()
        return per_seg

    with pytest.raises(ValueError, match="value_only_closure is required"):
        seg_opt.step(seg_closure)
    seg_opt.step(seg_closure, value_only_closure=seg_val_only)
    assert_close(seg_p.detach(), target, atol=1e-3, rtol=1e-3)


def test_mirror_spline_inverse_and_bspline_prefilter_reconstruction():
    n, f64 = 12, torch.float64
    inv_t = _mirror_spline_inverse_t(n, torch.device("cpu"))
    assert _mirror_spline_inverse_t(n, torch.device("cpu")) is inv_t

    a = torch.zeros((n, n), dtype=f64)
    idx = torch.arange(n)
    a[idx, idx] = 4.0 / 6.0
    a[idx[:-1], idx[:-1] + 1] = a[idx[1:], idx[1:] - 1] = 1.0 / 6.0
    a[0, 1], a[-1, -2] = a[0, 1] * 2.0, a[-1, -2] * 2.0
    assert_close(a @ inv_t.T, torch.eye(n, dtype=f64), atol=1e-12, rtol=1e-12)

    gen = torch.Generator().manual_seed(3)
    values = torch.randn((2, 6, 7, 8), dtype=f64, generator=gen)
    assert _solve_bspline_float64(values.clone()).shape == values.shape
    c1 = _solve_bspline_float64(values[:, :1, :1, :].expand_as(values).clone())[0, 0, 0]
    padded = torch.cat([c1[1:2], c1, c1[-2:-1]])
    reconstructed = (padded[:-2] + 4.0 * padded[1:-1] + padded[2:]) / 6.0
    assert_close(reconstructed, values[0, 0, 0], atol=1e-10, rtol=1e-10)


def test_grid_scorer_intra_packing_and_exact_backend_contracts():
    ref, db = load_target_pose()
    lig = find_ligand_block(ref)

    two_pose = repeat_pose_stack(ref, 2)
    with pytest.raises(ValueError, match="one reference pose"):
        ExactBackend.from_pose_stack(two_pose, lig, db)

    exact = ExactBackend.from_pose_stack(ref, lig, db)
    e_default = exact.score(ref)
    with exact.rep_scale(0.1):
        e_scaled = exact.score(ref)
    assert_close(e_default, exact.score(ref))
    assert torch.isfinite(e_scaled).all() and float(e_scaled.sum()) < float(
        e_default.sum()
    )

    with pytest.raises(RuntimeError, match="boom"):
        with exact.rep_scale(0.05):
            raise RuntimeError("boom")
    assert_close(exact.score(ref), e_default)

    scorer = GridBackend.from_pose_stack(ref, lig, db, kin_dtype=torch.float64)._scorer(
        torch.device("cpu"), torch.float32
    )
    start, n_lig = int(ref.block_coord_offset[0, lig]), ref.block_type(0, lig).n_atoms
    lig_coords = ref.coords[:, start : start + n_lig].to(torch.float32).clone()

    lig_f64 = lig_coords.double()
    with pytest.raises(TypeError, match="scorer works on"):
        scorer.value_and_grad(lig_f64)

    ch = scorer.grid_channels(lig_coords)
    assert ch.shape == (1, 4) and torch.isfinite(ch).all()

    e_unp, g_unp = scorer.value_and_grad(lig_coords)
    bp_unp = scorer.block_pair_energies(lig_coords)

    ips = scorer.live_ligand_intra.ligand_pose_stack
    ltypes, lconns = ips.block_type_ind64, ips.inter_residue_connections64
    with pytest.raises(ValueError, match="presence mask"):
        scorer.set_intra_topology(
            ltypes,
            lconns,
            packed_index=torch.arange(n_lig, dtype=torch.int64)[None],
            present=None,
        )

    packed_idx = torch.arange(n_lig, dtype=torch.int64)[None]
    present = torch.ones((1, n_lig), dtype=torch.bool)
    for _ in range(2):
        scorer.set_intra_topology(
            ltypes, lconns, packed_index=packed_idx, present=present
        )
    e_p, g_p = scorer.value_and_grad(lig_coords)
    assert_close(e_p, e_unp, atol=1e-5, rtol=1e-5)
    assert_close(g_p, g_unp, atol=1e-5, rtol=1e-5)
    assert_close(scorer.block_pair_energies(lig_coords), bp_unp, atol=1e-5, rtol=1e-5)

    e_ng, g_ng = scorer._intra_term(lig_coords, need_gradient=False)
    assert g_ng is None and torch.isfinite(e_ng).all()

    scorer.set_intra_topology(
        ltypes.expand(2, -1),
        lconns.expand(2, -1, -1, -1),
        packed_index=packed_idx.expand(2, -1),
        present=present.expand(2, -1),
    )
    bad_batch = lig_coords.expand(3, -1, -1)
    with pytest.raises(ValueError, match="dividing the batch"):
        scorer._packed_intra_coords(bad_batch)

    scorer.set_intra_topology(None)
    assert scorer._intra_packing is None
