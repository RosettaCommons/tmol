"""WholePosePlan native modality coverage, parity, weight ramping, and graph capture."""

import pytest
import torch

from tests.data import DATA
import tmol
from tmol import ScoreType, pose_stack_from_file
from tmol.score import beta2016_score_function
from tmol.score._score_function import FrozenContextScoringModule
from tmol.score._standard_terms import ConstraintEnergyTerm
from tmol_core.scoring.plan import (
    PLAN_CONSTRAINT,
    PLAN_DISULFIDE,
    PLAN_METAL,
    PLAN_NA_TORSION,
)


def _get_plan(scorer, coords):
    inner = scorer._masked if isinstance(scorer, FrozenContextScoringModule) else scorer
    return inner._get_whole_pose_plan(coords)


def _eval_eager(scorer, coords):
    inner = scorer._masked if isinstance(scorer, FrozenContextScoringModule) else scorer
    saved_plan = inner._whole_pose_plan
    saved_checked = inner._whole_pose_plan_checked
    inner._whole_pose_plan = None
    inner._whole_pose_plan_checked = True
    try:
        c = coords.detach().clone().requires_grad_(True)
        e = scorer(c)
        (g,) = torch.autograd.grad(e.sum(), c)
        return e.detach(), g.detach()
    finally:
        inner._whole_pose_plan = saved_plan
        inner._whole_pose_plan_checked = saved_checked


def _assert_parity(e_plan, g_plan, e_ref, g_ref, dtype):
    if dtype == torch.float32:
        torch.testing.assert_close(e_plan, e_ref, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(g_plan, g_ref, rtol=1e-4, atol=5e-4)
    else:
        torch.testing.assert_close(e_plan, e_ref, rtol=1e-12, atol=1e-11)
        torch.testing.assert_close(g_plan, g_ref, rtol=1e-12, atol=1e-11)


def _constrained_ubq(device):
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 10, 1]]], dtype=torch.int32, device=device),
        torch.tensor([[8.0, 0.5]], dtype=torch.float32, device=device),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_angle,
        torch.tensor(
            [[[0, 1, 1], [0, 2, 1], [0, 3, 1]]], dtype=torch.int32, device=device
        ),
        torch.tensor([[1.8, 0.2]], dtype=torch.float32, device=device),
    )
    target = pose.coords[0, 1].detach() + torch.tensor([0.5, -0.3, 0.2], device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate,
        torch.tensor([[[0, 0, 1]]], dtype=torch.int32, device=device),
        torch.tensor(
            [[0.2, target[0].item(), target[1].item(), target[2].item(), 0.5]],
            dtype=torch.float32,
            device=device,
        ),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.bounded,
        torch.tensor(
            [
                [[0, 0, 1], [0, 1, 1]],
                [[0, 0, 1], [0, 5, 1]],
                [[0, 0, 1], [0, 15, 1]],
                [[0, 0, 1], [0, 30, 1]],
            ],
            dtype=torch.int32,
            device=device,
        ),
        torch.tensor(
            [
                [5.0, 10.0, 0.5, 1.0],
                [1.0, 25.0, 0.5, 1.0],
                [1.0, 8.0, 40.0, 1.0],
                [1.0, 5.0, 0.5, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.circularharmonic,
        torch.tensor(
            [[[0, 4, 0], [0, 4, 1], [0, 4, 2], [0, 5, 0]]],
            dtype=torch.int32,
            device=device,
        ),
        torch.tensor([[1.0, 0.3, 0.1]], dtype=torch.float32, device=device),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.coordinate_flatbottom,
        torch.tensor([[[0, 2, 1]], [[0, 3, 1]]], dtype=torch.int32, device=device),
        torch.tensor(
            [
                [target[0].item(), target[1].item(), target[2].item(), 2.0, 0.1],
                [target[0].item(), target[1].item(), target[2].item(), 2.0, 100.0],
            ],
            dtype=torch.float32,
            device=device,
        ),
    )
    return pose.replace(constraint_set=cs)


@pytest.mark.parametrize(
    "fixture_path,with_constraints,test_movable,prepare_ligands,expected_bit",
    [
        ("pdb/3plc.pdb", False, True, False, PLAN_DISULFIDE),
        ("pdb/1bna.pdb", False, False, False, PLAN_NA_TORSION),
        ("pdb/3zp8.pdb", False, False, False, PLAN_NA_TORSION),
        (
            "metal_fixtures/zn_tetrahedral_3ks3.cif.zst",
            False,
            True,
            True,
            PLAN_METAL,
        ),
        (
            "metal_fixtures/heme_myoglobin_5yce.cif.zst",
            False,
            True,
            True,
            PLAN_METAL,
        ),
        ("pdb/1ubq.pdb", True, False, False, PLAN_CONSTRAINT),
    ],
)
def test_whole_pose_plan_modality_parity_and_cuda_graph(
    fixture_path,
    with_constraints,
    test_movable,
    prepare_ligands,
    expected_bit,
    default_database,
    torch_device,
):
    if with_constraints:
        pose = _constrained_ubq(torch_device)
        param_db = default_database
    else:
        pose, ctx = pose_stack_from_file(
            DATA / fixture_path,
            device=torch_device,
            prepare_ligands=prepare_ligands,
            optimize_hydrogens=False,
            return_context=True,
        )
        param_db = ctx.parameter_database
    sfxn = beta2016_score_function(param_db=param_db, device=torch_device)
    if with_constraints:
        sfxn.set_weight(ScoreType.constraint, 1.0)

    masks = [None]
    if test_movable:
        mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
        mb[0, : pose.max_n_blocks // 2] = True
        masks.append(mb)

    for mb in masks:
        scorer = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mb)
        plan = _get_plan(scorer, pose.coords)
        assert plan is not None
        assert plan._extra_terms == ()
        assert plan._term_mask & expected_bit

        for dtype in (torch.float32, torch.float64):
            coords = pose.coords.to(dtype=dtype)
            e_ref, g_ref = _eval_eager(scorer, coords)
            c_plan = coords.detach().clone().requires_grad_(True)
            e_plan = scorer(c_plan)
            (g_plan,) = torch.autograd.grad(e_plan.sum(), c_plan)
            _assert_parity(e_plan.detach(), g_plan.detach(), e_ref, g_ref, dtype)

        if torch_device.type == "cuda":
            assert scorer.enable_plan_cuda_graph(pose.coords) is True
            c_pg = pose.coords.detach().clone().requires_grad_(True)
            e_pg = scorer(c_pg)
            (g_pg,) = torch.autograd.grad(e_pg.sum(), c_pg)
            e_ref, g_ref = _eval_eager(scorer, pose.coords)
            _assert_parity(e_pg.detach(), g_pg.detach(), e_ref, g_ref, torch.float32)

            scorer_cg = sfxn.render_whole_pose_scoring_module(
                pose, cuda_graph=True, movable_blocks=mb
            )
            plan_cg = _get_plan(scorer_cg, pose.coords)
            assert plan_cg is not None
            assert len(plan_cg._vg_graphs) == 0
            c_cg = pose.coords.detach().clone().requires_grad_(True)
            e_cg = scorer_cg(c_cg)
            (g_cg,) = torch.autograd.grad(e_cg.sum(), c_cg)
            _assert_parity(e_cg.detach(), g_cg.detach(), e_ref, g_ref, torch.float32)


def test_whole_pose_plan_constraint_weight_ramp_and_custom_fallback(
    default_database, torch_device
):
    pose = _constrained_ubq(torch_device)
    sfxn = beta2016_score_function(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sfxn._retain_zero_weight_terms = True
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(scorer, pose.coords)
    assert plan is not None and plan._extra_terms == ()

    for w_cst in (1.0, 0.5, 0.0):
        w = scorer.weights.clone()
        row = 0
        for term in scorer.term_modules:
            if "Constraint" in term.classname:
                w[row, 0] = w_cst
            row += term.n_score_types
        scorer.weights = w
        c = pose.coords.detach().clone().requires_grad_(True)
        e_p = scorer(c)
        (g_p,) = torch.autograd.grad(e_p.sum(), c)
        e_r, g_r = _eval_eager(scorer, pose.coords)
        _assert_parity(e_p.detach(), g_p.detach(), e_r, g_r, torch.float32)

    # Custom Python constraint function falls back to _extra_terms with exact parity.
    def custom_cst(atoms, params):
        return ((atoms[:, 0] - atoms[:, 1]) ** 2).sum(dim=-1) * params[:, 0]

    ubq = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        custom_cst,
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[0.5]], dtype=torch.float32, device=torch_device),
    )
    p_custom = ubq.replace(constraint_set=cs)
    sf_custom = beta2016_score_function(param_db=default_database, device=torch_device)
    sf_custom.set_weight(ScoreType.constraint, 1.0)
    sc_custom = sf_custom.render_whole_pose_scoring_module(p_custom)
    plan_custom = _get_plan(sc_custom, p_custom.coords)
    assert plan_custom is not None and len(plan_custom._extra_terms) == 1
    e_r, g_r = _eval_eager(sc_custom, p_custom.coords)
    c = p_custom.coords.detach().clone().requires_grad_(True)
    e_p = sc_custom(c)
    (g_p,) = torch.autograd.grad(e_p.sum(), c)
    _assert_parity(e_p.detach(), g_p.detach(), e_r, g_r, torch.float32)


@pytest.mark.parametrize("rswitch", [2.0, 1.2])
def test_whole_pose_plan_bounded_fp64_cutoff_and_tail(
    rswitch, default_database, torch_device
):
    """FP64 bounded constraints preserve Torch eager's float32 cutoff and rswitch**2."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    coords = pose.coords.to(dtype=torch.float64).clone()
    off0 = int(pose.block_coord_offset[0, 0])
    off1 = int(pose.block_coord_offset[0, 1])
    off2 = int(pose.block_coord_offset[0, 2])
    off3 = int(pose.block_coord_offset[0, 3])
    origin = coords[0, off0 + 1].clone()
    # ub=1.0, sd=0.3 -> float32(1.0 + 0.5 * 0.3) = 1.149999976 < 1.15 < float64(1.150000006).
    coords[0, off1 + 1] = origin + torch.tensor(
        [1.15, 0.0, 0.0], dtype=torch.float64, device=torch_device
    )
    # Well into linear tail (rswitch=1.2 tests float32 rswitch**2 parity).
    coords[0, off2 + 1] = origin + torch.tensor(
        [2.5, 0.0, 0.0], dtype=torch.float64, device=torch_device
    )
    # Inside quadratic upper region.
    coords[0, off3 + 1] = origin + torch.tensor(
        [1.08, 0.0, 0.0], dtype=torch.float64, device=torch_device
    )
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.bounded,
        torch.tensor(
            [
                [[0, 0, 1], [0, 1, 1]],
                [[0, 0, 1], [0, 2, 1]],
                [[0, 0, 1], [0, 3, 1]],
            ],
            dtype=torch.int32,
            device=torch_device,
        ),
        torch.tensor(
            [
                [0.5, 1.0, 0.3, rswitch],
                [0.5, 1.0, 0.3, rswitch],
                [0.5, 1.0, 0.3, rswitch],
            ],
            dtype=torch.float32,
            device=torch_device,
        ),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(scorer, coords)
    assert plan is not None and plan._term_mask == PLAN_CONSTRAINT

    e_ref, g_ref = _eval_eager(scorer, coords)
    c = coords.detach().clone().requires_grad_(True)
    e_plan = scorer(c)
    (g_plan,) = torch.autograd.grad(e_plan.sum(), c)
    _assert_parity(e_plan.detach(), g_plan.detach(), e_ref, g_ref, torch.float64)


def test_whole_pose_plan_na_only_energy_tensor_plan(default_database, torch_device):
    """NA-only EnergyTensorPlan archive (no connection/spatial tables) binds WholePosePlan."""
    from tmol.score import EnergyTensorPlan

    pose = pose_stack_from_file(DATA / "pdb/1bna.pdb", device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.na_torsion, 1.0)
    sfxn.set_weight(ScoreType.na_torsion_well, 1.0)
    live = sfxn.render_whole_pose_scoring_module(pose)
    e_ref, g_ref = _eval_eager(live, pose.coords)

    bound = EnergyTensorPlan.from_pose(
        pose, scorer=sfxn, optimize_hydrogens=False
    ).bind(device=torch_device, dtype=torch.float32)
    plan = bound.scorer._whole_pose_plan
    assert plan is not None
    assert plan._term_mask == PLAN_NA_TORSION
    assert plan._extra_terms == ()

    retained = {
        t.untyped_storage()
        for t in plan._binding_tensors(bound.scorer.weights, torch.float32)
    }
    assert plan._tail_f64_overrides
    assert all(t.untyped_storage() in retained for _, t in plan._tail_f64_overrides)

    c = pose.coords.detach().clone().requires_grad_(True)
    e_plan = bound.scorer(c)
    (g_plan,) = torch.autograd.grad(e_plan.sum(), c)
    _assert_parity(e_plan.detach(), g_plan.detach(), e_ref, g_ref, torch.float32)


def test_whole_pose_plan_higher_order_derivatives_constraint(
    default_database, torch_device
):
    """Stock constraint-only WholePosePlan scorers preserve create_graph=True."""
    pose_c = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 10, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[8.0, 0.5]], dtype=torch.float32, device=torch_device),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_angle,
        torch.tensor(
            [[[0, 1, 1], [0, 2, 1], [0, 3, 1]]], dtype=torch.int32, device=torch_device
        ),
        torch.tensor([[1.8, 0.2]], dtype=torch.float32, device=torch_device),
    )
    target = pose_c.coords[0, 1].detach() + torch.tensor(
        [0.5, -0.3, 0.2], device=torch_device, dtype=pose_c.coords.dtype
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate,
        torch.tensor([[[0, 0, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor(
            [[0.2, float(target[0]), float(target[1]), float(target[2]), 0.5]],
            dtype=torch.float32,
            device=torch_device,
        ),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.bounded,
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[5.0, 10.0, 0.5, 1.0]], dtype=torch.float32, device=torch_device),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.coordinate_flatbottom,
        torch.tensor([[[0, 2, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor(
            [[float(target[0]), float(target[1]), float(target[2]), 2.0, 0.1]],
            dtype=torch.float32,
            device=torch_device,
        ),
    )
    pose_c = pose_c.replace(constraint_set=cs)
    sf_c = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sf_c.set_weight(ScoreType.constraint, 1.0)
    sc_c = sf_c.render_whole_pose_scoring_module(pose_c)
    plan_c = _get_plan(sc_c, pose_c.coords)
    assert plan_c is not None and plan_c._term_mask == PLAN_CONSTRAINT

    coords_c = pose_c.coords.to(dtype=torch.float64).detach().requires_grad_(True)
    direction_c = torch.sin(
        torch.arange(coords_c.numel(), device=torch_device, dtype=coords_c.dtype)
    ).reshape_as(coords_c)
    direction_c = direction_c / direction_c.norm()

    (g_c,) = torch.autograd.grad(sc_c(coords_c).sum(), coords_c, create_graph=True)
    (hvp_c,) = torch.autograd.grad(g_c, coords_c, direction_c)
    step = 1e-5
    _, g_plus = _eval_eager(sc_c, coords_c.detach() + step * direction_c)
    _, g_minus = _eval_eager(sc_c, coords_c.detach() - step * direction_c)
    fd_c = (g_plus - g_minus) / (2 * step)
    torch.testing.assert_close(hvp_c, fd_c, rtol=1e-4, atol=1e-4)
    assert hvp_c.abs().max() > 0


def test_whole_pose_plan_mixed_constraint_higher_order_derivatives(
    default_database, torch_device
):
    """Mixed WholePosePlan with constraints preserves constraint create_graph=True HVP."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[1.1, 0.5]], dtype=torch.float32, device=torch_device),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(sc, pose.coords)
    assert plan is not None
    assert plan._term_mask & PLAN_CONSTRAINT
    assert plan._term_mask & ~PLAN_CONSTRAINT
    assert plan._mixed_higher_order is True

    off0 = int(pose.block_coord_offset[0, 0])
    coords = pose.coords.detach().clone().requires_grad_(True)
    tangent = torch.zeros_like(coords)
    tangent[0, off0 + 1, 0] = 1.0

    (g_plan,) = torch.autograd.grad(sc(coords).sum(), coords, create_graph=True)
    assert g_plan.requires_grad
    (hvp_plan,) = torch.autograd.grad(g_plan, coords, tangent)

    inner = sc._masked if isinstance(sc, FrozenContextScoringModule) else sc
    saved_plan, saved_checked = inner._whole_pose_plan, inner._whole_pose_plan_checked
    inner._whole_pose_plan, inner._whole_pose_plan_checked = None, True
    try:
        c_ref = pose.coords.detach().clone().requires_grad_(True)
        (g_ref,) = torch.autograd.grad(sc(c_ref).sum(), c_ref, create_graph=True)
        (hvp_ref,) = torch.autograd.grad(g_ref, c_ref, tangent)
    finally:
        inner._whole_pose_plan, inner._whole_pose_plan_checked = (
            saved_plan,
            saved_checked,
        )

    torch.testing.assert_close(g_plan.detach(), g_ref.detach(), rtol=1e-4, atol=5e-4)
    torch.testing.assert_close(hvp_plan, hvp_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        hvp_plan.norm(),
        torch.tensor(8.13474776, dtype=coords.dtype, device=torch_device),
        rtol=1e-4,
        atol=1e-4,
    )


def test_whole_pose_plan_higher_order_saved_weights_inplace_error(
    default_database, torch_device
):
    """In-place weight mutation after forward raises on create_graph=True backward."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device),
        torch.tensor([[1.1, 0.5]], dtype=torch.float32, device=torch_device),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(sc, pose.coords)
    assert plan is not None and plan._term_mask == PLAN_CONSTRAINT

    coords = pose.coords.detach().clone().requires_grad_(True)
    e = sc(coords)
    sc.weights.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(e.sum(), coords, create_graph=True)


def _harmonic_ubq(device):
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=device),
        torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=device),
    )
    return pose.replace(constraint_set=cs)


def test_whole_pose_plan_functorch_jvp_and_jacrev(default_database, torch_device):
    """Constraint-only and mixed WholePosePlan support torch.func.jvp and jacrev."""
    pose = _harmonic_ubq(torch_device)
    x = pose.coords.detach().clone()
    tangent = torch.zeros_like(x)
    tangent[0, 1, 0] = 1.0

    # Constraint-only scorer
    sf_c = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sf_c.set_weight(ScoreType.constraint, 1.0)
    sc_c = sf_c.render_whole_pose_scoring_module(pose)
    plan_c = _get_plan(sc_c, x)
    assert plan_c is not None and plan_c._term_mask == PLAN_CONSTRAINT

    e_jvp_c, d_jvp_c = torch.func.jvp(sc_c, (x,), (tangent,))
    e_ref_c, g_ref_c = _eval_eager(sc_c, x)
    torch.testing.assert_close(e_jvp_c, e_ref_c, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(
        d_jvp_c,
        torch.tensor([-3.4439628], dtype=x.dtype, device=torch_device),
        rtol=1e-5,
        atol=1e-5,
    )
    with torch.autograd.forward_ad.dual_level():
        dual_e = sc_c(torch.autograd.forward_ad.make_dual(x, tangent))
        _, dual_t = torch.autograd.forward_ad.unpack_dual(dual_e)
        torch.testing.assert_close(dual_t, d_jvp_c, rtol=1e-5, atol=1e-5)

    jr_c = torch.func.jacrev(sc_c)(x)
    torch.testing.assert_close(jr_c.squeeze(0), g_ref_c, rtol=1e-4, atol=5e-4)

    # Mixed cart_lengths + constraint scorer
    sf_m = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sf_m.set_weight(ScoreType.cart_lengths, 0.1)
    sf_m.set_weight(ScoreType.constraint, 1.0)
    sc_m = sf_m.render_whole_pose_scoring_module(pose)
    plan_m = _get_plan(sc_m, x)
    assert plan_m is not None and plan_m._mixed_higher_order is True

    e_jvp_m, d_jvp_m = torch.func.jvp(sc_m, (x,), (tangent,))
    e_ref_m, g_ref_m = _eval_eager(sc_m, x)
    torch.testing.assert_close(e_jvp_m, e_ref_m, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(
        d_jvp_m, (g_ref_m * tangent).sum(dim=(1, 2)), rtol=1e-4, atol=5e-4
    )
    jr_m = torch.func.jacrev(sc_m)(x)
    torch.testing.assert_close(jr_m.squeeze(0), g_ref_m, rtol=1e-4, atol=5e-4)


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_saved_constraint_params_inplace_error(
    mixed, default_database, torch_device
):
    """In-place constraint_params mutation after forward raises on create_graph=True."""
    pose = _harmonic_ubq(torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(sc, pose.coords)
    assert plan is not None and plan._mixed_higher_order is mixed

    coords = pose.coords.detach().clone().requires_grad_(True)
    e = sc(coords)
    pose.constraint_set.constraint_params[:, 1].mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(e.sum(), coords, create_graph=True)


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_coord_hook_fires_once(
    mixed, default_database, torch_device
):
    """Coordinate hooks fire once under create_graph=True and preserve HVP."""
    pose = _harmonic_ubq(torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(sc, pose.coords)
    assert plan is not None and plan._mixed_higher_order is mixed

    tangent = torch.zeros_like(pose.coords)
    tangent[0, 1, 0] = 1.0

    def run_plan_with_hook():
        c = pose.coords.detach().clone().requires_grad_(True)
        calls = [0]

        def hook(grad):
            calls[0] += 1
            return 2.0 * grad

        c.register_hook(hook)
        e = sc(c)
        (g,) = torch.autograd.grad(e.sum(), c, create_graph=True)
        first_calls = calls[0]
        (hvp,) = torch.autograd.grad(g, c, tangent)
        return first_calls, calls[0], g.detach(), hvp.detach()

    def run_eager_unhooked():
        inner = sc._masked if isinstance(sc, FrozenContextScoringModule) else sc
        sp, sch = inner._whole_pose_plan, inner._whole_pose_plan_checked
        inner._whole_pose_plan, inner._whole_pose_plan_checked = None, True
        try:
            c = pose.coords.detach().clone().requires_grad_(True)
            e = sc(c)
            (g,) = torch.autograd.grad(e.sum(), c, create_graph=True)
            (hvp,) = torch.autograd.grad(g, c, tangent)
            return g.detach(), hvp.detach()
        finally:
            inner._whole_pose_plan, inner._whole_pose_plan_checked = sp, sch

    c1_plan, c2_plan, g_plan, hvp_plan = run_plan_with_hook()
    g_ref, hvp_ref = run_eager_unhooked()
    assert c1_plan == 1
    assert c2_plan == 2
    torch.testing.assert_close(g_plan, 2.0 * g_ref, rtol=1e-4, atol=5e-4)
    torch.testing.assert_close(hvp_plan, 4.0 * hvp_ref, rtol=1e-4, atol=5e-4)
    if not mixed:
        torch.testing.assert_close(
            g_plan.norm(),
            torch.tensor(63.45750, dtype=g_plan.dtype, device=torch_device),
            rtol=1e-4,
            atol=1e-4,
        )


def test_whole_pose_plan_saved_weights_inplace_error_disulfide(
    default_database, torch_device
):
    """In-place weight mutation after forward raises on non-constraint WholePosePlan."""
    pose = pose_stack_from_file(DATA / "pdb/3plc.pdb", device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.disulfide, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    plan = _get_plan(sc, pose.coords)
    assert plan is not None and plan._term_mask == PLAN_DISULFIDE

    coords = pose.coords.detach().clone().requires_grad_(True)
    e = sc(coords)
    sc.weights.mul_(2.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(e.sum(), coords)


def test_whole_pose_plan_constraint_ref_functorch(default_database, torch_device):
    """Constraint + ref WholePosePlan preserves ref energy across functorch transforms."""
    pose = _harmonic_ubq(torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sfxn.set_weight(ScoreType.ref, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    x = pose.coords.detach().clone()
    plan = _get_plan(sc, x)
    assert plan is not None
    assert plan._term_mask == PLAN_CONSTRAINT
    assert plan._ref_per_pose is not None

    tangent = torch.zeros_like(x)
    tangent[0, 1, 0] = 1.0

    e_direct = sc(x)
    e_ref, g_ref = _eval_eager(sc, x)
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    e_vmap = torch.func.vmap(sc)(x.unsqueeze(0))

    torch.testing.assert_close(e_direct, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(e_jvp, e_direct, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(e_vmap.squeeze(0), e_direct, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(
        d_jvp, (g_ref * tangent).sum(dim=(1, 2)), rtol=1e-4, atol=1e-4
    )

    g_sq = torch.func.grad(lambda y: (sc(y) ** 2).sum())(x)
    g_sq_dir = (g_sq * tangent).sum()
    x64 = x.double()
    t64 = tangent.double()
    eps = 1e-6
    fd_sq = ((sc(x64 + eps * t64) ** 2).sum() - (sc(x64 - eps * t64) ** 2).sum()) / (
        2 * eps
    )
    torch.testing.assert_close(g_sq_dir, fd_sq.to(x.dtype), rtol=1e-4, atol=1e-3)


def test_whole_pose_plan_circularharmonic_functorch_and_forward_ad(
    default_database, torch_device
):
    """Stock circularharmonic preserves analytical derivatives under jvp/jacrev/forward_ad."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=torch_device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.circularharmonic,
        torch.tensor(
            [[[0, 4, 0], [0, 4, 1], [0, 4, 2], [0, 5, 0]]],
            dtype=torch.int32,
            device=torch_device,
        ),
        torch.tensor([[1.0, 0.3, 0.1]], dtype=torch.float32, device=torch_device),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    x = pose.coords.detach().clone()
    plan = _get_plan(sc, x)
    assert plan is not None
    assert plan._term_mask == PLAN_CONSTRAINT
    assert plan._tail_f32[-4].tolist() == [4]

    batch = torch.stack((x, x + 0.02 * x.sin()))
    expected_batch = torch.stack([sc(c) for c in batch])
    torch.testing.assert_close(torch.vmap(sc)(batch), expected_batch)
    with torch.inference_mode():
        torch.testing.assert_close(torch.vmap(sc)(batch.clone()), expected_batch)

    off4 = int(pose.block_coord_offset[0, 4])
    tangent = torch.zeros_like(x)
    tangent[0, off4, 0] = 1.0

    x64 = x.double()
    t64 = tangent.double()
    eps = 1e-6
    fd = (sc(x64 + eps * t64) - sc(x64 - eps * t64)) / (2 * eps)
    expected = fd.to(x.dtype)

    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    torch.testing.assert_close(e_jvp, sc(x), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(d_jvp, expected, rtol=1e-4, atol=1e-4)

    jr = torch.func.jacrev(sc)(x)
    d_jr = (jr.squeeze(0) * tangent).sum().unsqueeze(0)
    torch.testing.assert_close(d_jr, expected, rtol=1e-4, atol=1e-4)

    with torch.autograd.forward_ad.dual_level():
        dual_e = sc(torch.autograd.forward_ad.make_dual(x, tangent))
        _, d_fad = torch.autograd.forward_ad.unpack_dual(dual_e)
    torch.testing.assert_close(d_fad, expected, rtol=1e-4, atol=1e-4)


def test_whole_pose_plan_mixed_grad_of_jvp_preserves_constraint_curvature(
    default_database, torch_device
):
    """Mixed WholePosePlan preserves harmonic curvature through grad(jvp)."""
    pose = _harmonic_ubq(torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    x = pose.coords.detach().clone()
    plan = _get_plan(sc, x)
    assert plan is not None and plan._mixed_higher_order is True

    tangent = torch.zeros_like(x)
    tangent[0, 1, 0] = 1.0

    # Non-zero cart_lengths: jvp matches eager and d/dt matches first-order grad.
    # Native cart_lengths is first-order only (zero 2nd derivative in autograd/functorch),
    # so d/dx of jvp preserves harmonic constraint curvature and matches eager mixed HVP.
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    e_ref, g_ref = _eval_eager(sc, x)
    torch.testing.assert_close(e_jvp, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(
        d_jvp, (g_ref * tangent).sum(dim=(1, 2)), rtol=1e-4, atol=5e-4
    )
    g_dt = torch.func.grad(lambda tg: torch.func.jvp(sc, (x,), (tg,))[1].sum())(tangent)
    torch.testing.assert_close(g_dt, g_ref, rtol=1e-4, atol=5e-4)
    hvp_nonzero = torch.func.grad(
        lambda y: torch.func.jvp(sc, (y,), (tangent,))[1].sum()
    )(x)

    inner = sc._masked if isinstance(sc, FrozenContextScoringModule) else sc
    sp, sch = inner._whole_pose_plan, inner._whole_pose_plan_checked
    inner._whole_pose_plan, inner._whole_pose_plan_checked = None, True
    try:
        c_eager = x.detach().clone().requires_grad_(True)
        (g_eager,) = torch.autograd.grad(sc(c_eager).sum(), c_eager, create_graph=True)
        (hvp_eager_mixed,) = torch.autograd.grad(g_eager, c_eager, tangent)
    finally:
        inner._whole_pose_plan, inner._whole_pose_plan_checked = sp, sch

    # Zero cart_lengths weight: central difference gives the exact pure harmonic HVP.
    w_zero = sc.weights.clone()
    w_zero[0, 0] = 0.0
    sc.weights = w_zero
    hvp_zero = torch.func.grad(lambda y: torch.func.jvp(sc, (y,), (tangent,))[1].sum())(
        x
    )

    x64 = x.double()
    t64 = tangent.double()
    eps = 1e-6

    def grad_at(z):
        z = z.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(sc(z).sum(), z)
        return g

    fd_hvp = ((grad_at(x64 + eps * t64) - grad_at(x64 - eps * t64)) / (2 * eps)).to(
        x.dtype
    )
    torch.testing.assert_close(hvp_nonzero, hvp_eager_mixed, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hvp_nonzero, fd_hvp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hvp_zero, fd_hvp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        hvp_zero.norm(),
        torch.tensor(8.4220628, dtype=x.dtype, device=torch_device),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.parametrize("empty_mode", ["none", "empty"])
def test_whole_pose_plan_empty_constraints_jacrev(
    empty_mode, default_database, torch_device
):
    """Empty constraint WholePosePlan supports jacrev without _CoordinateIndependentScore."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    if empty_mode == "empty":
        pose = pose.replace(
            constraint_set=tmol.ConstraintSet.create_empty(
                n_poses=1, device=torch_device
            )
        )
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    x = pose.coords.detach().clone()
    plan = _get_plan(sc, x)
    assert plan is not None
    assert plan._term_mask == PLAN_CONSTRAINT
    assert plan._has_constraints is False

    jr = torch.func.jacrev(sc)(x)
    assert jr.shape == (1, *x.shape)
    torch.testing.assert_close(jr, torch.zeros_like(jr), rtol=0.0, atol=0.0)


def test_whole_pose_plan_weight_only_forward_ad(default_database, torch_device):
    """Weight-only forward-mode AD preserves energy tangents for plan scorers."""
    pose_h = _harmonic_ubq(torch_device)
    sf_h = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sf_h.set_weight(ScoreType.constraint, 1.0)
    sc_h = sf_h.render_whole_pose_scoring_module(pose_h)
    x_h = pose_h.coords.detach().clone()
    e_h_ref, _ = _eval_eager(sc_h, x_h)
    w_h = sc_h.weights.detach().clone()
    with torch.autograd.forward_ad.dual_level():
        sc_h.weights = torch.autograd.forward_ad.make_dual(w_h, torch.ones_like(w_h))
        e_h_dual = sc_h(x_h)
        p_h, t_h = torch.autograd.forward_ad.unpack_dual(e_h_dual)
    sc_h.weights = w_h
    torch.testing.assert_close(p_h, e_h_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(t_h, e_h_ref, rtol=1e-5, atol=1e-4)

    # Non-constraint plan (disulfide), both full pose and frozen-context movable blocks.
    pose_d = pose_stack_from_file(DATA / "pdb/3plc.pdb", device=torch_device)
    sf_d = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sf_d.set_weight(ScoreType.disulfide, 1.0)
    mb = torch.zeros((1, pose_d.max_n_blocks), dtype=torch.bool, device=torch_device)
    mb[0, : pose_d.max_n_blocks // 2] = True
    for movable in (None, mb):
        sc_d = sf_d.render_whole_pose_scoring_module(pose_d, movable_blocks=movable)
        x_d = pose_d.coords.detach().clone()
        e_d_ref, _ = _eval_eager(sc_d, x_d)
        w_d = sc_d.weights.detach().clone()
        with torch.autograd.forward_ad.dual_level():
            sc_d.weights = torch.autograd.forward_ad.make_dual(
                w_d, torch.ones_like(w_d)
            )
            e_d_dual = sc_d(x_d)
            p_d, t_d = torch.autograd.forward_ad.unpack_dual(e_d_dual)
        sc_d.weights = w_d
        torch.testing.assert_close(p_d, e_d_ref, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(t_d, e_d_ref, rtol=1e-5, atol=1e-4)


def test_constraint_plan_rejects_changed_coordinate_layout(
    default_database, torch_device
):
    pose = _harmonic_ubq(torch_device)
    score = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    score.set_weight(ScoreType.constraint, 1.0)
    scorer = score.render_whole_pose_scoring_module(pose)
    # An extra atom is safe to allocate but no longer matches the prepared stride.
    larger = torch.cat((pose.coords, pose.coords[:, :1]), dim=1)
    with pytest.raises(ValueError, match="coordinate.*shape"):
        scorer(larger)


def test_mixed_circular_constraint_hvp_matches_eager(default_database, torch_device):
    pose = _constrained_ubq(torch_device)
    score = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    score.set_weight(ScoreType.constraint, 1.0)
    scorer = score.render_whole_pose_scoring_module(pose)
    x = pose.coords.double().requires_grad_()
    direction = torch.sin(
        torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    ).reshape_as(x)
    assert 4 in _get_plan(scorer, x)._tail_f32[-4].tolist()

    def hvp():
        (g,) = torch.autograd.grad(scorer(x).sum(), x, create_graph=True)
        return torch.autograd.grad(g, x, direction)[0]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(scorer, "_whole_pose_plan", None)
        patch.setattr(scorer, "_whole_pose_plan_checked", True)
        reference = hvp()
    assert reference.norm() > 0
    torch.testing.assert_close(hvp(), reference, rtol=1e-12, atol=1e-11)
    grad_jvp = torch.func.grad(
        lambda y: torch.func.jvp(scorer, (y,), (direction,))[1].sum()
    )
    torch.testing.assert_close(grad_jvp(x), reference, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("mixed", [False, True])
def test_circular_and_harmonic_preserve_harmonic_curvature_and_vmap(
    mixed, default_database, torch_device
):
    """Circular restraint does not suppress harmonic HVP, grad(jvp), or vmap."""
    pose = _harmonic_ubq(torch_device)
    cs = pose.constraint_set.add_constraints(
        ConstraintEnergyTerm.circularharmonic,
        torch.tensor(
            [[[0, 4, 0], [0, 4, 1], [0, 4, 2], [0, 5, 0]]],
            dtype=torch.int32,
            device=torch_device,
        ),
        torch.tensor([[1.0, 0.3, 0.1]], dtype=torch.float32, device=torch_device),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    sc = sfxn.render_whole_pose_scoring_module(pose)
    x = pose.coords.detach().clone()
    tangent = torch.zeros_like(x)
    tangent[0, 1, 0] = 1.0
    plan = _get_plan(sc, x)
    assert plan is not None and plan._mixed_higher_order is mixed

    c = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(sc(c).sum(), c, create_graph=True)
    assert g.requires_grad
    (hvp,) = torch.autograd.grad(g, c, tangent)
    hvp_jvp = torch.func.grad(lambda y: torch.func.jvp(sc, (y,), (tangent,))[1].sum())(
        x
    )

    expected_norm = torch.tensor(8.4220628, dtype=x.dtype, device=torch_device)
    torch.testing.assert_close(hvp.norm(), expected_norm, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(hvp_jvp, hvp, rtol=1e-4, atol=1e-4)

    if not mixed:
        batch = torch.stack((x, x + 0.02 * tangent))
        expected = torch.stack([sc(sample) for sample in batch])
        torch.testing.assert_close(torch.func.vmap(sc)(batch), expected)


@pytest.mark.parametrize("mixed", [False, True])
def test_forward_ad_through_constraint_params(mixed, default_database, torch_device):
    """Forward-mode AD and jvp through constraint_params preserve exact tangents."""
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    atoms = torch.tensor(
        [[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device
    )
    p = torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=torch_device)
    dp = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    x = pose.coords.detach().clone()
    dx = torch.zeros_like(x)
    dx[0, 1, 0] = 1.0

    with torch.autograd.forward_ad.dual_level():
        p_dual = torch.autograd.forward_ad.make_dual(p, dp)
        cs = tmol.ConstraintSet.create_empty(
            n_poses=1, device=torch_device
        ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p_dual)
        sc = sfxn.render_whole_pose_scoring_module(pose.replace(constraint_set=cs))
        primal, tangent_p = torch.autograd.forward_ad.unpack_dual(sc(x))
        assert tangent_p is not None
        torch.testing.assert_close(
            tangent_p,
            torch.tensor([-22.4356], dtype=x.dtype, device=torch_device),
            rtol=1e-4,
            atol=1e-3,
        )
        # Simultaneous dual coordinates and dual constraint_params.
        _, tangent_both = torch.autograd.forward_ad.unpack_dual(
            sc(torch.autograd.forward_ad.make_dual(x, dx))
        )
        assert tangent_both is not None

    # Compare simultaneous tangent against finite difference wrt x plus tangent_p.
    cs_primal = tmol.ConstraintSet.create_empty(
        n_poses=1, device=torch_device
    ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p)
    sc_primal = sfxn.render_whole_pose_scoring_module(
        pose.replace(constraint_set=cs_primal)
    )
    e_ref, g_ref = _eval_eager(sc_primal, x)
    torch.testing.assert_close(primal, e_ref, rtol=1e-5, atol=1e-4)
    expected_both = tangent_p + (g_ref * dx).sum(dim=(1, 2))
    torch.testing.assert_close(tangent_both, expected_both, rtol=1e-4, atol=1e-3)

    # Warm the plan with plain constraint_params before live replacement.
    e_warm = sc_primal(x)
    torch.testing.assert_close(e_warm, e_ref, rtol=1e-5, atol=1e-4)
    assert sc_primal._whole_pose_plan is not None

    def score_live_params(params, coords_in=x):
        old = cs_primal.constraint_params
        object.__setattr__(cs_primal, "constraint_params", params)
        try:
            return sc_primal(coords_in)
        finally:
            object.__setattr__(cs_primal, "constraint_params", old)

    # 1. torch.func.jvp wrt live constraint_params on a warmed plan.
    e_jvp, d_jvp = torch.func.jvp(score_live_params, (p,), (dp,))
    torch.testing.assert_close(e_jvp, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(d_jvp, tangent_p, rtol=1e-4, atol=1e-3)

    # 2. forward_ad (params alone + simultaneous coords and params) on a warmed plan.
    with torch.autograd.forward_ad.dual_level():
        p_live_dual = torch.autograd.forward_ad.make_dual(p, dp)
        e_lp, t_lp = torch.autograd.forward_ad.unpack_dual(
            score_live_params(p_live_dual)
        )
        _, t_lp_both = torch.autograd.forward_ad.unpack_dual(
            score_live_params(p_live_dual, torch.autograd.forward_ad.make_dual(x, dx))
        )
    assert t_lp is not None and t_lp_both is not None
    torch.testing.assert_close(e_lp, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(t_lp, tangent_p, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(t_lp_both, expected_both, rtol=1e-4, atol=1e-3)

    # 3. Reverse-mode autograd wrt live constraint_params on a warmed plan.
    p_req = p.detach().clone().requires_grad_(True)
    (g_p,) = torch.autograd.grad(score_live_params(p_req).sum(), p_req)
    torch.testing.assert_close(
        (g_p * dp).sum().reshape_as(tangent_p), tangent_p, rtol=1e-4, atol=1e-3
    )

    # 4. Plain non-dual replacement updates live energy rather than using stale baked values.
    p_alt = torch.tensor([[2.5, 1.25]], dtype=torch.float32, device=torch_device)
    cs_alt = tmol.ConstraintSet.create_empty(
        n_poses=1, device=torch_device
    ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p_alt)
    sc_alt = sfxn.render_whole_pose_scoring_module(pose.replace(constraint_set=cs_alt))
    e_alt_ref, _ = _eval_eager(sc_alt, x)
    e_live_alt = score_live_params(p_alt)
    torch.testing.assert_close(e_live_alt, e_alt_ref, rtol=1e-5, atol=1e-4)
    assert not torch.allclose(e_live_alt, e_ref)


@pytest.mark.parametrize("use_movable", [False, True])
def test_whole_pose_plan_grad_of_weight_jvp_wrt_dw(
    use_movable, default_database, torch_device
):
    """Differentiating JVP(w, dw) wrt dw preserves exact unweighted term energies."""
    pose = pose_stack_from_file(DATA / "pdb/3plc.pdb", device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.disulfide, 1.0)
    mb = None
    if use_movable:
        mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
        mb[0, : pose.max_n_blocks // 2] = True
    sc = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mb)
    x = pose.coords.detach().clone()
    w = sc.weights.detach().clone()
    dw = torch.ones_like(w)

    def score_with_w(weights):
        old = sc.weights
        sc.weights = weights
        try:
            return sc(x)
        finally:
            sc.weights = old

    g_dw = torch.func.grad(lambda d: torch.func.jvp(score_with_w, (w,), (d,))[1].sum())(
        dw
    )
    e_ref, _ = _eval_eager(sc, x)
    expected = e_ref.reshape_as(dw)
    torch.testing.assert_close(
        g_dw,
        torch.tensor([[-3.25716]], dtype=w.dtype, device=torch_device),
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(g_dw, expected, rtol=1e-5, atol=1e-4)

    # Raw forward_ad + reverse-mode grad wrt dw.
    dw_req = torch.ones_like(w, requires_grad=True)
    with torch.autograd.forward_ad.dual_level():
        sc.weights = torch.autograd.forward_ad.make_dual(w, dw_req)
        _, t_fad = torch.autograd.forward_ad.unpack_dual(sc(x))
    sc.weights = w
    (g_dw_fad,) = torch.autograd.grad(t_fad.sum(), dw_req)
    torch.testing.assert_close(g_dw_fad, expected, rtol=1e-5, atol=1e-4)


def test_frozen_offset_cache_updates_on_inplace_dual_weight_tangent(
    default_database, torch_device
):
    """FrozenContextScoringModule.offset does not cache stale dual weight tangents."""
    pose = pose_stack_from_file(DATA / "pdb/3plc.pdb", device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.disulfide, 1.0)
    mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
    mb[0, : pose.max_n_blocks // 2] = True
    sc = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mb)
    x = pose.coords.detach().clone()
    w = sc.weights.detach().clone()
    dw = torch.ones_like(w)

    with torch.autograd.forward_ad.dual_level():
        sc.weights = torch.autograd.forward_ad.make_dual(w, dw)
        _, t1 = torch.autograd.forward_ad.unpack_dual(sc(x))
        dw.mul_(3.0)
        _, t2 = torch.autograd.forward_ad.unpack_dual(sc(x))
    sc.weights = w
    assert t1 is not None and t2 is not None
    torch.testing.assert_close(t2, 3.0 * t1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("use_movable", [False, True])
def test_cuda_graph_bypasses_for_forward_ad_jvp_and_vmap(
    cuda_graph, use_movable, default_database, torch_device
):
    """Explicit CUDA graphs bypass cleanly for forward_ad, jvp, and vmap."""
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test requires CUDA")
    pose = _harmonic_ubq(torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    mb = None
    if use_movable:
        mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
        mb[0, : pose.max_n_blocks // 2] = True
    sc = sfxn.render_whole_pose_scoring_module(
        pose, cuda_graph=cuda_graph, movable_blocks=mb
    )
    x = pose.coords.detach().clone()
    tangent = torch.zeros_like(x)
    tangent[0, 1, 0] = 1.0
    e_ref, g_ref = _eval_eager(sc, x)
    expected_t = (g_ref * tangent).sum(dim=(1, 2))

    # torch.func.jvp
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    torch.testing.assert_close(e_jvp, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(d_jvp, expected_t, rtol=1e-4, atol=1e-4)

    # forward_ad with requires_grad=False, requires_grad=True, and under no_grad()
    for req_grad, no_grad in ((False, False), (True, False), (True, True)):
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx, torch.autograd.forward_ad.dual_level():
            x_in = x.detach().clone().requires_grad_(req_grad)
            e_d = sc(torch.autograd.forward_ad.make_dual(x_in, tangent))
            p_d, t_d = torch.autograd.forward_ad.unpack_dual(e_d)
        assert t_d is not None
        torch.testing.assert_close(p_d, e_ref, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(t_d, expected_t, rtol=1e-4, atol=1e-4)

    # forward_ad through weights
    w = sc.weights.detach().clone()
    with torch.autograd.forward_ad.dual_level():
        sc.weights = torch.autograd.forward_ad.make_dual(w, torch.ones_like(w))
        p_w, t_w = torch.autograd.forward_ad.unpack_dual(sc(x))
    sc.weights = w
    assert t_w is not None
    torch.testing.assert_close(p_w, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(t_w, e_ref, rtol=1e-5, atol=1e-4)

    # vmap
    batch = torch.stack((x, x + 0.02 * tangent))
    expected_batch = torch.stack([sc(sample) for sample in batch])
    torch.testing.assert_close(
        torch.func.vmap(sc)(batch), expected_batch, rtol=1e-5, atol=1e-4
    )


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("use_movable", [False, True])
def test_cuda_graph_defers_capture_for_dual_constraint_params(
    cuda_graph, mixed, use_movable, default_database, torch_device
):
    """Rendering with dual constraint_params and cuda_graph defers capture cleanly."""
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test requires CUDA")
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    atoms = torch.tensor(
        [[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device
    )
    p = torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=torch_device)
    dp = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    mb = None
    if use_movable:
        mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=torch_device)
        mb[0, : pose.max_n_blocks // 2] = True
    x = pose.coords.detach().clone()
    dx = torch.zeros_like(x)
    dx[0, 1, 0] = 1.0

    cs_ref = tmol.ConstraintSet.create_empty(
        n_poses=1, device=torch_device
    ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p)
    sc_ref = sfxn.render_whole_pose_scoring_module(
        pose.replace(constraint_set=cs_ref), movable_blocks=mb
    )
    e_ref, g_ref = _eval_eager(sc_ref, x)

    with torch.autograd.forward_ad.dual_level():
        p_dual = torch.autograd.forward_ad.make_dual(p, dp)
        cs = tmol.ConstraintSet.create_empty(
            n_poses=1, device=torch_device
        ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p_dual)
        sc = sfxn.render_whole_pose_scoring_module(
            pose.replace(constraint_set=cs),
            cuda_graph=cuda_graph,
            movable_blocks=mb,
        )
        inner = sc._masked if isinstance(sc, FrozenContextScoringModule) else sc
        assert not inner._cuda_graphs
        assert inner._deferred_cuda_graph_mode == (
            "both" if cuda_graph is True else cuda_graph
        )
        primal, tangent_p = torch.autograd.forward_ad.unpack_dual(sc(x))
        assert tangent_p is not None
        torch.testing.assert_close(primal, e_ref, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(
            tangent_p,
            torch.tensor([-22.4356], dtype=x.dtype, device=torch_device),
            rtol=1e-4,
            atol=1e-3,
        )
        _, tangent_both = torch.autograd.forward_ad.unpack_dual(
            sc(torch.autograd.forward_ad.make_dual(x, dx))
        )
        assert tangent_both is not None
        expected_both = tangent_p + (g_ref * dx).sum(dim=(1, 2))
        torch.testing.assert_close(tangent_both, expected_both, rtol=1e-4, atol=1e-3)
        assert not inner._cuda_graphs

    # Once outside dual_level(), plain calls capture lazily and match eager.
    x_plain = x.detach().clone().requires_grad_(True)
    e_plain = sc(x_plain)
    assert inner._deferred_cuda_graph_mode is None
    assert inner._cuda_graphs
    torch.testing.assert_close(e_plain, e_ref, rtol=1e-5, atol=1e-4)
    (g_plain,) = torch.autograd.grad(e_plain.sum(), x_plain)
    torch.testing.assert_close(g_plain, g_ref, rtol=1e-4, atol=5e-4)
    # Forward-only plain call also matches eager.
    with torch.no_grad():
        e_nograd = sc(x)
    torch.testing.assert_close(e_nograd, e_ref, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
def test_cuda_graph_bypasses_on_post_capture_constraint_params_replacement(
    cuda_graph, mixed, default_database, torch_device
):
    """Post-capture constraint_params replacement bypasses stale CUDA graph replay."""
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test requires CUDA")
    pose = pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=torch_device)
    atoms = torch.tensor(
        [[[0, 0, 1], [0, 1, 1]]], dtype=torch.int32, device=torch_device
    )
    p = torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=torch_device)
    dp = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=torch_device)
    p_alt = torch.tensor([[2.5, 1.25]], dtype=torch.float32, device=torch_device)
    sfxn = tmol.ScoreFunction(param_db=default_database, device=torch_device)
    if mixed:
        sfxn.set_weight(ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    x = pose.coords.detach().clone()
    dx = torch.zeros_like(x)
    dx[0, 1, 0] = 1.0

    cs = tmol.ConstraintSet.create_empty(
        n_poses=1, device=torch_device
    ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p)
    sc = sfxn.render_whole_pose_scoring_module(
        pose.replace(constraint_set=cs), cuda_graph=cuda_graph
    )
    assert sc._cuda_graphs
    assert sc._constraint_param_snapshots
    e_ref, g_ref = _eval_eager(sc, x)
    # Warm CUDA graph replay with original constraint_params.
    torch.testing.assert_close(sc(x), e_ref, rtol=1e-5, atol=1e-4)

    cs_alt = tmol.ConstraintSet.create_empty(
        n_poses=1, device=torch_device
    ).add_constraints(ConstraintEnergyTerm.harmonic, atoms, p_alt)
    e_alt_ref, _ = _eval_eager(
        sfxn.render_whole_pose_scoring_module(pose.replace(constraint_set=cs_alt)), x
    )
    if not mixed:
        torch.testing.assert_close(
            e_alt_ref,
            torch.tensor([1.08902], dtype=x.dtype, device=torch_device),
            rtol=1e-4,
            atol=1e-4,
        )

    def score_live(params, coords_in=x):
        old = cs.constraint_params
        object.__setattr__(cs, "constraint_params", params)
        try:
            return sc(coords_in)
        finally:
            object.__setattr__(cs, "constraint_params", old)

    expected_dp = torch.tensor([-22.4356], dtype=x.dtype, device=torch_device)
    expected_both = expected_dp + (g_ref * dx).sum(dim=(1, 2))

    # 1. Plain replacement returns live energy (1.08902 for pure), not stale replay.
    e_live = score_live(p_alt)
    torch.testing.assert_close(e_live, e_alt_ref, rtol=1e-5, atol=1e-4)
    assert not torch.allclose(e_live, e_ref)

    # 2. Raw forward_ad on replaced constraint_params (and simultaneous coords).
    with torch.autograd.forward_ad.dual_level():
        p_dual = torch.autograd.forward_ad.make_dual(p, dp)
        e_d, t_d = torch.autograd.forward_ad.unpack_dual(score_live(p_dual))
        _, t_both = torch.autograd.forward_ad.unpack_dual(
            score_live(p_dual, torch.autograd.forward_ad.make_dual(x, dx))
        )
    assert t_d is not None and t_both is not None
    torch.testing.assert_close(e_d, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(t_d, expected_dp, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(t_both, expected_both, rtol=1e-4, atol=1e-3)

    # 3. torch.func.jvp on replaced constraint_params.
    e_jvp, d_jvp = torch.func.jvp(score_live, (p,), (dp,))
    torch.testing.assert_close(e_jvp, e_ref, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(d_jvp, expected_dp, rtol=1e-4, atol=1e-3)
