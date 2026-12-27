"""CPU contracts for LBFGS_Armijo, mirror B-spline prefiltering, GridScorer intra packing, and ExactBackend."""

from __future__ import annotations

import pytest
import torch

from tmol.dock import ExactBackend
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.pose import repeat_pose_stack
from tmol.score.gridscore.grid import _mirror_spline_inverse_t, _solve_bspline_float64
from tmol.tests.ligand.complexes import find_ligand_block, load_target_pose


def test_lbfgs_armijo_param_validation_lifecycle_state_dict_and_segments(capsys):
    x = torch.nn.Parameter(torch.tensor([3.0, -2.0, 1.5], dtype=torch.float64))

    # Validation errors on add_param_group and settings.
    opt0 = LBFGS_Armijo([x])
    with pytest.raises(ValueError, match="per-parameter options"):
        opt0.add_param_group({"params": [x]})
    opt0.param_groups.clear()
    with pytest.raises(TypeError, match="param_group must be a dict"):
        opt0.add_param_group("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ordered collection"):
        LBFGS_Armijo([{"params": {x}}])
    with pytest.raises(ValueError, match="exactly one parameter tensor"):
        LBFGS_Armijo([x, torch.nn.Parameter(torch.zeros(1))])
    with pytest.raises(TypeError, match="must be \\(name, Tensor\\) pairs"):
        LBFGS_Armijo([(123, x)])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be a Tensor"):
        LBFGS_Armijo(["not-a-tensor"])  # type: ignore[list-item]
    non_leaf = x * 2.0
    with pytest.raises(ValueError, match="non-leaf Tensor"):
        LBFGS_Armijo([non_leaf])

    # Named parameter tuple + zero_grad(set_to_none=False) + state_dict resume + reset/release.
    target_opt = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    p = torch.nn.Parameter(torch.tensor([4.0, -3.0, 2.0], dtype=torch.float64))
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

    # Exercise grad_fn detachment path inside zero_grad(set_to_none=False).
    p.grad = (p * 2.0).clone()
    opt.zero_grad(set_to_none=False)
    assert p.grad is not None and float(p.grad.abs().sum()) == 0.0

    opt.step(closure)
    assert capsys.readouterr().out != ""

    # Resume on a fresh optimizer via state_dict() / load_state_dict().
    saved_state = opt.state_dict()
    p_resumed = torch.nn.Parameter(p.detach().clone())
    opt_resumed = LBFGS_Armijo([("coords", p_resumed)], max_iter=10, history_size=4)
    opt_resumed.load_state_dict(saved_state)
    assert opt_resumed.state[p_resumed]["n_iter"] == opt.state[p]["n_iter"]
    resumed_closure = make_closure(opt_resumed, p_resumed)
    opt_resumed.step(resumed_closure)
    torch.testing.assert_close(p_resumed.detach(), target_opt, atol=1e-4, rtol=1e-4)

    # Exercise reset() and release() on the original optimizer.
    opt.reset()
    opt.release()
    assert opt.state[p]["n_iter"] == 0
    opt.param_groups[0]["max_iter"] = 10
    initial_loss = opt.step(closure)
    assert float(initial_loss.detach()) > 0.0
    assert float((p.detach() - target_opt).square().sum()) < 1e-8
    torch.testing.assert_close(p.detach(), target_opt, atol=1e-4, rtol=1e-4)

    # Ragged segment_ids + fixed_iterations + value_only_line_search on float32.
    seg_p = torch.nn.Parameter(
        torch.tensor([2.0, -1.0, 3.0, 4.0, -2.0], dtype=torch.float32)
    )
    seg_ids = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)
    target = torch.tensor([0.5, -0.5, 1.0, -1.0, 0.0], dtype=torch.float32)

    with pytest.raises(AssertionError, match="one entry per parameter"):
        LBFGS_Armijo([seg_p], segment_ids=torch.zeros(2, dtype=torch.int64))

    seg_opt = LBFGS_Armijo(
        [seg_p],
        max_iter=15,
        history_size=4,
        segment_ids=seg_ids,
        fixed_iterations=True,
        value_only_line_search=True,
    )

    def seg_val_only():
        with torch.no_grad():
            diff2 = (seg_p - target).square()
            return torch.stack([diff2[:2].sum(), diff2[2:].sum()])

    def seg_closure():
        seg_opt.zero_grad()
        diff2 = (seg_p - target).square()
        per_seg = torch.stack([diff2[:2].sum(), diff2[2:].sum()])
        per_seg.sum().backward()
        return per_seg

    with pytest.raises(ValueError, match="value_only_closure is required"):
        seg_opt.step(seg_closure)

    seg_opt.step(seg_closure, value_only_closure=seg_val_only)
    torch.testing.assert_close(seg_p.detach(), target, atol=1e-3, rtol=1e-3)


def test_mirror_spline_inverse_and_bspline_prefilter_reconstruction():
    n = 12
    inv_t = _mirror_spline_inverse_t(n, torch.device("cpu"))
    # Cached hit returns the exact same tensor object.
    assert _mirror_spline_inverse_t(n, torch.device("cpu")) is inv_t

    # Reconstruct tridiagonal mirror-boundary cubic B-spline operator A and check A @ inv = I.
    a = torch.zeros((n, n), dtype=torch.float64)
    for i in range(n):
        a[i, i] = 4.0 / 6.0
        if i > 0:
            a[i, i - 1] += 1.0 / 6.0
        else:
            a[i, 1] += 1.0 / 6.0
        if i + 1 < n:
            a[i, i + 1] += 1.0 / 6.0
        else:
            a[i, n - 2] += 1.0 / 6.0
    torch.testing.assert_close(
        a @ inv_t.T, torch.eye(n, dtype=torch.float64), atol=1e-12, rtol=1e-12
    )

    # 3D _solve_bspline_float64 applied to a smooth grid satisfies A_x A_y A_z c = values.
    gen = torch.Generator().manual_seed(3)
    values = torch.randn((2, 6, 7, 8), dtype=torch.float64, generator=gen)
    coeffs = _solve_bspline_float64(values.clone())
    assert coeffs.shape == values.shape
    # Check 1D mirror stencil along last axis after solving 1D-constant volume.
    v1 = values[:, :1, :1, :].expand(2, 6, 7, 8).clone()
    c1 = _solve_bspline_float64(v1.clone())
    c1_slice = c1[0, 0, 0]
    padded = torch.cat([c1_slice[1:2], c1_slice, c1_slice[-2:-1]])
    reconstructed = (padded[:-2] + 4.0 * padded[1:-1] + padded[2:]) / 6.0
    torch.testing.assert_close(reconstructed, values[0, 0, 0], atol=1e-10, rtol=1e-10)


def test_grid_scorer_intra_packing_and_exact_backend_contracts():
    reference, param_db = load_target_pose()
    ligand_block = find_ligand_block(reference)

    # ExactBackend rejects multi-pose reference stack and restores weights across rep_scale.
    two_pose = repeat_pose_stack(reference, 2)
    with pytest.raises(ValueError, match="one reference pose"):
        ExactBackend.from_pose_stack(two_pose, ligand_block, param_db)

    exact = ExactBackend.from_pose_stack(reference, ligand_block, param_db)
    e_default = exact.score(reference)
    with exact.rep_scale(0.1):
        e_scaled = exact.score(reference)
    e_restored = exact.score(reference)
    torch.testing.assert_close(e_default, e_restored)
    assert torch.isfinite(e_scaled).all()
    assert float(e_scaled.sum()) < float(e_default.sum())

    # Exception inside rep_scale still restores repulsion weight.
    with pytest.raises(RuntimeError, match="boom"):
        with exact.rep_scale(0.05):
            raise RuntimeError("boom")
    torch.testing.assert_close(exact.score(reference), e_default)

    # GridBackend / GridScorer per-pose intra packing, grid_channels, and error guards.
    from tmol.dock import GridBackend

    grid_backend = GridBackend.from_pose_stack(
        reference, ligand_block, param_db, kin_dtype=torch.float64
    )
    scorer = grid_backend._scorer(torch.device("cpu"), torch.float32)
    lig_start = int(reference.block_coord_offset[0, ligand_block])
    lig_bt = int(reference.block_type_ind[0, ligand_block])
    n_lig = int(reference.packed_block_types.n_atoms[lig_bt])
    lig_coords = (
        reference.coords[:, lig_start : lig_start + n_lig].to(torch.float32).clone()
    )

    # Dtype mismatch in _score raises TypeError.
    with pytest.raises(TypeError, match="scorer works on"):
        scorer.value_and_grad(lig_coords.double())

    ch = scorer.grid_channels(lig_coords)
    assert ch.shape == (1, 4) and torch.isfinite(ch).all()

    e_unpacked, g_unpacked = scorer.value_and_grad(lig_coords)
    bp_unpacked = scorer.block_pair_energies(lig_coords)

    # Missing present mask raises ValueError.
    intra_ps = scorer.live_ligand_intra.ligand_pose_stack
    live_types = intra_ps.block_type_ind64
    live_conns = intra_ps.inter_residue_connections64
    with pytest.raises(ValueError, match="presence mask"):
        scorer.set_intra_topology(
            live_types,
            live_conns,
            packed_index=torch.arange(n_lig, dtype=torch.int64)[None],
            present=None,
        )

    # Identity per-pose intra packing matches unpacked energies, gradients, and block pairs.
    packed_idx = torch.arange(n_lig, dtype=torch.int64)[None]
    present = torch.ones((1, n_lig), dtype=torch.bool)
    scorer.set_intra_topology(
        live_types, live_conns, packed_index=packed_idx, present=present
    )
    # Second call with same shape exercises in-place copy branch.
    scorer.set_intra_topology(
        live_types, live_conns, packed_index=packed_idx, present=present
    )
    e_packed, g_packed = scorer.value_and_grad(lig_coords)
    torch.testing.assert_close(e_packed, e_unpacked, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_packed, g_unpacked, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        scorer.block_pair_energies(lig_coords), bp_unpacked, atol=1e-5, rtol=1e-5
    )

    # need_gradient=False path with _intra_packing active.
    e_nograd, g_nograd = scorer._intra_term(lig_coords, need_gradient=False)
    assert g_nograd is None and torch.isfinite(e_nograd).all()

    # Non-divisible batch size raises ValueError.
    scorer.set_intra_topology(
        live_types.expand(2, -1),
        live_conns.expand(2, -1, -1, -1),
        packed_index=packed_idx.expand(2, -1),
        present=present.expand(2, -1),
    )
    with pytest.raises(ValueError, match="dividing the batch"):
        scorer._packed_intra_coords(lig_coords.expand(3, -1, -1))

    # Restoring None clears _intra_packing.
    scorer.set_intra_topology(None)
    assert scorer._intra_packing is None
