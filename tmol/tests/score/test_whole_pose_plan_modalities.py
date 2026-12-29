"""WholePosePlan native modality coverage, parity, weight ramping, and graph capture."""

from contextlib import contextmanager

import pytest
import torch
from torch.autograd import forward_ad as fw_ad
from torch.testing import assert_close

from tests.data import DATA
import tmol
from tmol import ScoreType, pose_stack_from_file
from tmol.score import EnergyTensorPlan, beta2016_score_function
from tmol.score._score_function import FrozenContextScoringModule
from tmol.score._standard_terms import ConstraintEnergyTerm
from tmol_core.scoring.plan import (
    PLAN_CONSTRAINT,
    PLAN_DISULFIDE,
    PLAN_METAL,
    PLAN_NA_TORSION,
)

_HARMONIC_ATOMS = (((0, 0, 1), (0, 1, 1)),)
_CIRCULAR_SPEC = (
    ConstraintEnergyTerm.circularharmonic,
    (((0, 4, 0), (0, 4, 1), (0, 4, 2), (0, 5, 0)),),
    ((1.0, 0.3, 0.1),),
)
_BOUNDED_ATOMS = (
    ((0, 0, 1), (0, 1, 1)),
    ((0, 0, 1), (0, 5, 1)),
    ((0, 0, 1), (0, 15, 1)),
    ((0, 0, 1), (0, 30, 1)),
)
_BOUNDED_PARAMS = (
    (5.0, 10.0, 0.5, 1.0),
    (1.0, 25.0, 0.5, 1.0),
    (1.0, 8.0, 40.0, 1.0),
    (1.0, 5.0, 0.5, 1.0),
)


def _load_pose(rel_path, device):
    return pose_stack_from_file(DATA / rel_path, device=device)


def _ubq(device):
    return _load_pose("pdb/1ubq.pdb", device)


def _plc(device):
    return _load_pose("pdb/3plc.pdb", device)


def _inner(scorer):
    return scorer._masked if isinstance(scorer, FrozenContextScoringModule) else scorer


def _get_plan(scorer, coords):
    return _inner(scorer)._get_whole_pose_plan(coords)


def _assert_plan(scorer, coords, *, mask=None, extra=None, mixed=None):
    plan = _get_plan(scorer, coords)
    assert plan is not None
    if mask is not None:
        assert plan._term_mask == mask
    if extra is not None:
        assert (
            plan._extra_terms == () if extra == 0 else len(plan._extra_terms) == extra
        )
    if mixed is not None:
        assert plan._mixed_higher_order is mixed
    return plan


@contextmanager
def _eager_mode(scorer):
    inner = _inner(scorer)
    saved = inner._whole_pose_plan, inner._whole_pose_plan_checked
    inner._whole_pose_plan, inner._whole_pose_plan_checked = None, True
    try:
        yield
    finally:
        inner._whole_pose_plan, inner._whole_pose_plan_checked = saved


@contextmanager
def _with_weights(sc, weights):
    old = sc.weights
    sc.weights = weights
    try:
        yield
    finally:
        sc.weights = old


@contextmanager
def _dual_weights(sc, w, dw):
    with fw_ad.dual_level(), _with_weights(sc, fw_ad.make_dual(w, dw)):
        yield


def _detach(tensor, *, requires_grad=False):
    return tensor.detach().clone().requires_grad_(requires_grad)


def _close_e(a, b):
    assert_close(a, b, rtol=1e-5, atol=1e-4)


def _close_g(a, b, atol=5e-4, *, rtol=1e-4):
    assert_close(a, b, rtol=rtol, atol=atol)


def _close_d(a, b):
    assert_close(a, b, rtol=1e-4, atol=1e-3)


def _eval_grad(scorer, coords):
    c = _detach(coords, requires_grad=True)
    e = scorer(c)
    (g,) = torch.autograd.grad(e.sum(), c)
    return e.detach(), g.detach()


def _eval_eager(scorer, coords):
    with _eager_mode(scorer):
        return _eval_grad(scorer, coords)


def _eval_hvp(scorer, coords, tangent, *, eager=False):
    def run():
        c = _detach(coords, requires_grad=True)
        (g,) = torch.autograd.grad(scorer(c).sum(), c, create_graph=True)
        (hvp,) = torch.autograd.grad(g, c, tangent)
        return g, hvp

    if eager:
        with _eager_mode(scorer):
            return run()
    return run()


def _dot(g, t):
    return (g * t).sum(dim=(1, 2))


def _assert_saved_inplace_error(sc, coords, mutate, *, create_graph=True):
    c = _detach(coords, requires_grad=True)
    e = sc(c)
    mutate()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(e.sum(), c, create_graph=create_graph)


def _grad_jvp(scorer, coords, tangent):
    return torch.func.grad(lambda y: torch.func.jvp(scorer, (y,), (tangent,))[1].sum())(
        coords
    )


def _assert_parity(e_plan, g_plan, e_ref, g_ref, dtype):
    if dtype == torch.float32:
        _close_e(e_plan, e_ref)
        _close_g(g_plan, g_ref)
    else:
        assert_close(e_plan, e_ref, rtol=1e-12, atol=1e-11)
        assert_close(g_plan, g_ref, rtol=1e-12, atol=1e-11)


def _half_movable(pose, device, enabled=True):
    if not enabled:
        return None
    mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=device)
    mb[0, : pose.max_n_blocks // 2] = True
    return mb


def _unit_tangent(coords, atom_idx=1):
    t = torch.zeros_like(coords)
    t[0, atom_idx, 0] = 1.0
    return t


def _require_cuda(device):
    if device.type != "cuda":
        pytest.skip("CUDA graph test requires CUDA")


def _scalar_ref(value, ref):
    return torch.tensor(value, dtype=ref.dtype, device=ref.device)


def _fd_directional(fn, x, tangent, eps=1e-6):
    x64, t64 = x.double(), tangent.double()
    return ((fn(x64 + eps * t64) - fn(x64 - eps * t64)) / (2 * eps)).to(x.dtype)


def _assert_jvp(sc, x, tangent, e_ref, expected_d, *, d_rtol=1e-4, d_atol=1e-4):
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    _close_e(e_jvp, e_ref)
    _close_g(d_jvp, expected_d, d_atol, rtol=d_rtol)
    return e_jvp, d_jvp


def _assert_vmap_batch(sc, x, delta, *, check_inference=False, **tol):
    batch = torch.stack((x, x + delta))
    expected = torch.stack([sc(sample) for sample in batch])
    assert_close(torch.func.vmap(sc)(batch), expected, **tol)
    if check_inference:
        with torch.inference_mode():
            assert_close(torch.func.vmap(sc)(batch.clone()), expected, **tol)


def _sfxn(param_db, device, *weights, beta=False):
    sf = (
        beta2016_score_function(param_db=param_db, device=device)
        if beta
        else tmol.ScoreFunction(param_db=param_db, device=device)
    )
    for score_type, weight in weights:
        sf.set_weight(score_type, weight)
    return sf


def _render_sfxn(db, dev, pose, *weights, beta=False, **kw):
    return _sfxn(db, dev, *weights, beta=beta).render_whole_pose_scoring_module(
        pose, **kw
    )


def _constraint_sfxn(db, dev, *, mixed=False):
    weights = ((ScoreType.cart_lengths, 0.1),) if mixed else ()
    return _sfxn(db, dev, *weights, (ScoreType.constraint, 1.0))


def _render_constraint(db, dev, pose, *, mixed=False, **kw):
    return _constraint_sfxn(db, dev, mixed=mixed).render_whole_pose_scoring_module(
        pose, **kw
    )


def _make_constraint_set(device, specs):
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=device)
    for fn, atoms, params in specs:
        a = torch.as_tensor(atoms, dtype=torch.int32, device=device)
        p = (
            params
            if torch.is_tensor(params)
            else torch.tensor(params, dtype=torch.float32, device=device)
        )
        cs = cs.add_constraints(fn, a, p)
    return cs


def _harmonic_cs(device, params):
    return _make_constraint_set(
        device, [(ConstraintEnergyTerm.harmonic, _HARMONIC_ATOMS, params)]
    )


def _harmonic_ubq(device, params=((1.0, 0.5),)):
    return _ubq(device).replace(constraint_set=_harmonic_cs(device, params))


def _render_harmonic_plan(db, dev, *, mixed=False, params=((1.0, 0.5),)):
    pose = _harmonic_ubq(dev, params=params)
    sc = _render_constraint(db, dev, pose, mixed=mixed)
    return pose, sc, _assert_plan(sc, pose.coords, mixed=mixed)


def _constrained_ubq(device, *, include_circular=True, full_bounded=True):
    pose = _ubq(device)
    t = pose.coords[0, 1].detach() + torch.tensor([0.5, -0.3, 0.2], device=device)
    tx, ty, tz = (float(v) for v in t)
    n, c = (None if full_bounded else 1), ConstraintEnergyTerm
    specs = [
        (c.harmonic, (((0, 0, 1), (0, 10, 1)),), ((8.0, 0.5),)),
        (c.harmonic_angle, (((0, 1, 1), (0, 2, 1), (0, 3, 1)),), ((1.8, 0.2),)),
        (c.harmonic_coordinate, (((0, 0, 1),),), ((0.2, tx, ty, tz, 0.5),)),
        (c.bounded, _BOUNDED_ATOMS[:n], _BOUNDED_PARAMS[:n]),
        (
            c.coordinate_flatbottom,
            (((0, 2, 1),), ((0, 3, 1),))[:n],
            ((tx, ty, tz, 2.0, 0.1), (tx, ty, tz, 2.0, 100.0))[:n],
        ),
    ]
    if include_circular:
        specs.insert(4, _CIRCULAR_SPEC)
    return pose.replace(constraint_set=_make_constraint_set(device, specs))


def _harmonic_ad_setup(db, dev, *, mixed):
    pose = _ubq(dev)
    p = torch.tensor([[1.0, 0.5]], dtype=torch.float32, device=dev)
    dp = torch.tensor([[1.0, 0.0]], dtype=torch.float32, device=dev)
    x = _detach(pose.coords)
    return pose, p, dp, _constraint_sfxn(db, dev, mixed=mixed), x, _unit_tangent(x)


def _render_ad_primal(ad, **kw):
    pose, p, _, sfxn, _, _ = ad
    cs = _harmonic_cs(p.device, p)
    return cs, sfxn.render_whole_pose_scoring_module(
        pose.replace(constraint_set=cs), **kw
    )


def _render_disulfide(db, dev, *, movable=False):
    pose = _plc(dev)
    sc = _render_sfxn(
        db,
        dev,
        pose,
        (ScoreType.disulfide, 1.0),
        movable_blocks=_half_movable(pose, dev, movable),
    )
    return pose, sc, _detach(pose.coords), _detach(sc.weights)


def _assert_weight_forward_ad(sc, x, e_ref):
    w = _detach(sc.weights)
    with _dual_weights(sc, w, torch.ones_like(w)):
        primal, tangent = fw_ad.unpack_dual(sc(x))
    assert tangent is not None
    _close_e(primal, e_ref)
    _close_e(tangent, e_ref)


def _check_plan_parity(scorer, coords, dtype=None, *, plan_first=False):
    dt = coords.dtype if dtype is None else dtype
    order = (_eval_grad, _eval_eager) if plan_first else (_eval_eager, _eval_grad)
    a, b = order[0](scorer, coords), order[1](scorer, coords)
    (e_plan, g_plan), (e_ref, g_ref) = (a, b) if plan_first else (b, a)
    _assert_parity(e_plan, g_plan, e_ref, g_ref, dt)
    return e_ref, g_ref


def _assert_live_constraint_param_ad(
    ad,
    sc,
    cs,
    e_ref,
    g_ref,
    expected_dp,
    *,
    check_scalar=None,
    check_rev=False,
    alt_first=False,
):
    pose, p, dp, sfxn, x, dx = ad
    expected_both = expected_dp + _dot(g_ref, dx)

    def score_live(params, coords_in=x):
        old = cs.constraint_params
        object.__setattr__(cs, "constraint_params", params)
        try:
            return sc(coords_in)
        finally:
            object.__setattr__(cs, "constraint_params", old)

    def check_alt():
        p_alt = torch.tensor([[2.5, 1.25]], dtype=torch.float32, device=x.device)
        alt_pose = pose.replace(constraint_set=_harmonic_cs(x.device, p_alt))
        e_alt_ref, _ = _eval_eager(sfxn.render_whole_pose_scoring_module(alt_pose), x)
        if check_scalar is not None:
            _close_g(e_alt_ref, _scalar_ref([check_scalar], x), 1e-4)
        e_live_alt = score_live(p_alt)
        _close_e(e_live_alt, e_alt_ref)
        assert not torch.allclose(e_live_alt, e_ref)

    def check_jvp():
        _assert_jvp(score_live, p, dp, e_ref, expected_dp, d_atol=1e-3)

    (check_alt if alt_first else check_jvp)()

    with fw_ad.dual_level():
        p_dual = fw_ad.make_dual(p, dp)
        e_d, t_d = fw_ad.unpack_dual(score_live(p_dual))
        _, t_both = fw_ad.unpack_dual(score_live(p_dual, fw_ad.make_dual(x, dx)))
    assert t_d is not None and t_both is not None
    _close_e(e_d, e_ref)
    _close_d(t_d, expected_dp)
    _close_d(t_both, expected_both)

    if check_rev:
        p_req = _detach(p, requires_grad=True)
        (g_p,) = torch.autograd.grad(score_live(p_req).sum(), p_req)
        _close_d((g_p * dp).sum().reshape_as(expected_dp), expected_dp)

    (check_jvp if alt_first else check_alt)()


def _dual_unpack(fn, x, tangent):
    with fw_ad.dual_level():
        return fw_ad.unpack_dual(fn(fw_ad.make_dual(x, tangent)))


def _assert_dual_param_render(ad, *, mb=None, cuda_graph=False, e_ref=None, g_ref=None):
    pose, p, dp, sfxn, x, dx = ad
    with fw_ad.dual_level():
        cs = _harmonic_cs(x.device, fw_ad.make_dual(p, dp))
        sc = sfxn.render_whole_pose_scoring_module(
            pose.replace(constraint_set=cs), cuda_graph=cuda_graph, movable_blocks=mb
        )
        inner = _inner(sc)
        if cuda_graph:
            assert not inner._cuda_graphs
            want_mode = "both" if cuda_graph is True else cuda_graph
            assert inner._deferred_cuda_graph_mode == want_mode
        primal, tangent_p = fw_ad.unpack_dual(sc(x))
        assert tangent_p is not None
        if e_ref is not None:
            _close_e(primal, e_ref)
        _close_d(tangent_p, _scalar_ref([-22.4356], x))
        _, tangent_both = fw_ad.unpack_dual(sc(fw_ad.make_dual(x, dx)))
        assert tangent_both is not None
        if g_ref is not None:
            _close_d(tangent_both, tangent_p + _dot(g_ref, dx))
        if cuda_graph:
            assert not inner._cuda_graphs
    return sc, inner, primal, tangent_p, tangent_both


def _sin_direction(coords):
    return torch.sin(
        torch.arange(coords.numel(), device=coords.device, dtype=coords.dtype)
    ).reshape_as(coords)


@pytest.mark.parametrize(
    "fixture_path,with_constraints,test_movable,prepare_ligands,expected_bit",
    [
        ("pdb/3plc.pdb", False, True, False, PLAN_DISULFIDE),
        ("pdb/1bna.pdb", False, False, False, PLAN_NA_TORSION),
        ("pdb/3zp8.pdb", False, False, False, PLAN_NA_TORSION),
        ("metal_fixtures/zn_tetrahedral_3ks3.cif.zst", False, True, True, PLAN_METAL),
        ("metal_fixtures/heme_myoglobin_5yce.cif.zst", False, True, True, PLAN_METAL),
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
        pose, param_db = _constrained_ubq(torch_device), default_database
    else:
        pose, ctx = pose_stack_from_file(
            DATA / fixture_path,
            device=torch_device,
            prepare_ligands=prepare_ligands,
            optimize_hydrogens=False,
            return_context=True,
        )
        param_db = ctx.parameter_database
    extra = ((ScoreType.constraint, 1.0),) if with_constraints else ()
    sfxn = _sfxn(param_db, torch_device, *extra, beta=True)

    for mb in (None, _half_movable(pose, torch_device)) if test_movable else (None,):
        scorer = sfxn.render_whole_pose_scoring_module(pose, movable_blocks=mb)
        plan = _assert_plan(scorer, pose.coords, extra=0)
        assert plan._term_mask & expected_bit

        for dtype in (torch.float32, torch.float64):
            _check_plan_parity(scorer, pose.coords.to(dtype=dtype), dtype)

        if torch_device.type == "cuda":
            assert scorer.enable_plan_cuda_graph(pose.coords) is True
            e_ref, g_ref = _check_plan_parity(
                scorer, pose.coords, torch.float32, plan_first=True
            )
            scorer_cg = sfxn.render_whole_pose_scoring_module(
                pose, cuda_graph=True, movable_blocks=mb
            )
            assert len(_assert_plan(scorer_cg, pose.coords)._vg_graphs) == 0
            _assert_parity(
                *_eval_grad(scorer_cg, pose.coords), e_ref, g_ref, torch.float32
            )


def test_whole_pose_plan_constraint_weight_ramp_and_custom_fallback(
    default_database, torch_device
):
    pose = _constrained_ubq(torch_device)
    sfxn = _sfxn(default_database, torch_device, (ScoreType.constraint, 1.0), beta=True)
    sfxn._retain_zero_weight_terms = True
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    _assert_plan(scorer, pose.coords, extra=0)

    for w_cst in (1.0, 0.5, 0.0):
        w = scorer.weights.clone()
        row = 0
        for term in scorer.term_modules:
            if "Constraint" in term.classname:
                w[row, 0] = w_cst
            row += term.n_score_types
        scorer.weights = w
        _check_plan_parity(scorer, pose.coords, torch.float32, plan_first=True)

    def custom_cst(atoms, params):
        return ((atoms[:, 0] - atoms[:, 1]) ** 2).sum(dim=-1) * params[:, 0]

    p_custom = _ubq(torch_device).replace(
        constraint_set=_make_constraint_set(
            torch_device, [(custom_cst, _HARMONIC_ATOMS, ((0.5,),))]
        )
    )
    sc_custom = _render_sfxn(
        default_database, torch_device, p_custom, (ScoreType.constraint, 1.0), beta=True
    )
    _assert_plan(sc_custom, p_custom.coords, extra=1)
    _check_plan_parity(sc_custom, p_custom.coords, torch.float32)


@pytest.mark.parametrize("rswitch", [2.0, 1.2])
def test_whole_pose_plan_bounded_fp64_cutoff_and_tail(
    rswitch, default_database, torch_device
):
    pose = _ubq(torch_device)
    coords = pose.coords.to(dtype=torch.float64).clone()
    offs = [int(pose.block_coord_offset[0, i]) for i in range(4)]
    origin = coords[0, offs[0] + 1].clone()
    # 1.15 sits between float32/float64 cutoff; 2.5 tests linear tail; 1.08 tests quadratic upper.
    for off, dx in zip(offs[1:], (1.15, 2.5, 1.08)):
        coords[0, off + 1] = origin + _scalar_ref([dx, 0.0, 0.0], coords)
    atoms = tuple(((0, 0, 1), (0, i, 1)) for i in (1, 2, 3))
    cs = _make_constraint_set(
        torch_device,
        [(ConstraintEnergyTerm.bounded, atoms, ((0.5, 1.0, 0.3, rswitch),) * 3)],
    )
    scorer = _render_constraint(
        default_database, torch_device, pose.replace(constraint_set=cs)
    )
    _assert_plan(scorer, coords, mask=PLAN_CONSTRAINT)
    _check_plan_parity(scorer, coords, torch.float64)


def test_whole_pose_plan_na_only_energy_tensor_plan(default_database, torch_device):
    pose = _load_pose("pdb/1bna.pdb", torch_device)
    sfxn = _sfxn(
        default_database,
        torch_device,
        (ScoreType.na_torsion, 1.0),
        (ScoreType.na_torsion_well, 1.0),
    )
    e_ref, g_ref = _eval_eager(sfxn.render_whole_pose_scoring_module(pose), pose.coords)
    bound = EnergyTensorPlan.from_pose(
        pose, scorer=sfxn, optimize_hydrogens=False
    ).bind(device=torch_device, dtype=torch.float32)
    plan = bound.scorer._whole_pose_plan
    assert (
        plan is not None
        and plan._term_mask == PLAN_NA_TORSION
        and plan._extra_terms == ()
    )
    retained = {
        t.untyped_storage()
        for t in plan._binding_tensors(bound.scorer.weights, torch.float32)
    }
    assert plan._tail_f64_overrides
    assert all(t.untyped_storage() in retained for _, t in plan._tail_f64_overrides)
    _assert_parity(*_eval_grad(bound.scorer, pose.coords), e_ref, g_ref, torch.float32)


def test_whole_pose_plan_higher_order_derivatives_constraint(
    default_database, torch_device
):
    pose = _constrained_ubq(torch_device, include_circular=False, full_bounded=False)
    sc = _render_constraint(default_database, torch_device, pose)
    _assert_plan(sc, pose.coords, mask=PLAN_CONSTRAINT)

    coords = pose.coords.to(dtype=torch.float64).detach()
    direction = _sin_direction(coords)
    direction = direction / direction.norm()
    _, hvp = _eval_hvp(sc, coords, direction)
    fd = _fd_directional(lambda y: _eval_eager(sc, y)[1], coords, direction, eps=1e-5)
    _close_g(hvp, fd, 1e-4)
    assert hvp.abs().max() > 0


def test_whole_pose_plan_mixed_constraint_higher_order_derivatives(
    default_database, torch_device
):
    pose, sc, plan = _render_harmonic_plan(
        default_database, torch_device, mixed=True, params=((1.1, 0.5),)
    )
    assert (plan._term_mask & PLAN_CONSTRAINT) and (plan._term_mask & ~PLAN_CONSTRAINT)

    tangent = _unit_tangent(pose.coords, int(pose.block_coord_offset[0, 0]) + 1)
    g_plan, hvp_plan = _eval_hvp(sc, pose.coords, tangent)
    assert g_plan.requires_grad
    g_ref, hvp_ref = _eval_hvp(sc, pose.coords, tangent, eager=True)

    _close_g(g_plan.detach(), g_ref.detach())
    assert_close(hvp_plan, hvp_ref, rtol=1e-5, atol=1e-5)
    _close_g(hvp_plan.norm(), _scalar_ref(8.13474776, pose.coords), 1e-4)


@pytest.mark.parametrize(
    "mode,expected_mask,create_graph",
    [("constraint", PLAN_CONSTRAINT, True), ("disulfide", PLAN_DISULFIDE, False)],
)
def test_whole_pose_plan_saved_weights_inplace_error(
    mode, expected_mask, create_graph, default_database, torch_device
):
    pose, score_type = (
        (_harmonic_ubq(torch_device, params=((1.1, 0.5),)), ScoreType.constraint)
        if mode == "constraint"
        else (_plc(torch_device), ScoreType.disulfide)
    )
    sc = _render_sfxn(default_database, torch_device, pose, (score_type, 1.0))
    _assert_plan(sc, pose.coords, mask=expected_mask)
    _assert_saved_inplace_error(
        sc, pose.coords, lambda: sc.weights.mul_(2.0), create_graph=create_graph
    )


def test_whole_pose_plan_functorch_jvp_and_jacrev(default_database, torch_device):
    pose = _harmonic_ubq(torch_device)
    x = _detach(pose.coords)
    tangent = _unit_tangent(x)
    for mixed in (False, True):
        sc = _render_constraint(default_database, torch_device, pose, mixed=mixed)
        _assert_plan(
            sc,
            x,
            mixed=True if mixed else None,
            mask=None if mixed else PLAN_CONSTRAINT,
        )
        e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
        e_ref, g_ref = _eval_eager(sc, x)
        _close_e(e_jvp, e_ref)
        if mixed:
            _close_g(d_jvp, _dot(g_ref, tangent), 5e-4)
        else:
            _close_g(d_jvp, _scalar_ref([-3.4439628], x), 1e-5, rtol=1e-5)
            assert_close(_dual_unpack(sc, x, tangent)[1], d_jvp, rtol=1e-5, atol=1e-5)
        _close_g(torch.func.jacrev(sc)(x).squeeze(0), g_ref)


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_saved_constraint_params_inplace_error(
    mixed, default_database, torch_device
):
    pose, sc, _ = _render_harmonic_plan(default_database, torch_device, mixed=mixed)
    _assert_saved_inplace_error(
        sc, pose.coords, lambda: pose.constraint_set.constraint_params[:, 1].mul_(2.0)
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_coord_hook_fires_once(
    mixed, default_database, torch_device
):
    pose, sc, _ = _render_harmonic_plan(default_database, torch_device, mixed=mixed)
    tangent = _unit_tangent(pose.coords)
    c = _detach(pose.coords, requires_grad=True)
    calls = [0]

    def hook(grad):
        calls[0] += 1
        return 2.0 * grad

    c.register_hook(hook)
    (g_plan,) = torch.autograd.grad(sc(c).sum(), c, create_graph=True)
    first_calls = calls[0]
    (hvp_plan,) = torch.autograd.grad(g_plan, c, tangent)
    g_ref, hvp_ref = _eval_hvp(sc, pose.coords, tangent, eager=True)

    assert first_calls == 1 and calls[0] == 2
    _close_g(g_plan.detach(), 2.0 * g_ref.detach())
    _close_g(hvp_plan.detach(), 4.0 * hvp_ref.detach())
    if not mixed:
        _close_g(g_plan.detach().norm(), _scalar_ref(63.45750, g_plan), 1e-4)


def test_whole_pose_plan_constraint_ref_functorch(default_database, torch_device):
    pose = _harmonic_ubq(torch_device)
    sc = _render_sfxn(
        default_database,
        torch_device,
        pose,
        (ScoreType.constraint, 1.0),
        (ScoreType.ref, 1.0),
    )
    x = _detach(pose.coords)
    assert _assert_plan(sc, x, mask=PLAN_CONSTRAINT)._ref_per_pose is not None

    tangent = _unit_tangent(x)
    e_direct = sc(x)
    e_ref, g_ref = _eval_eager(sc, x)
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    e_vmap = torch.func.vmap(sc)(x.unsqueeze(0))
    _close_e(e_direct, e_ref)
    _close_e(e_jvp, e_direct)
    _close_e(e_vmap.squeeze(0), e_direct)
    _close_g(d_jvp, _dot(g_ref, tangent), 1e-4)
    g_sq = torch.func.grad(lambda y: (sc(y) ** 2).sum())(x)
    _close_d(
        (g_sq * tangent).sum(),
        _fd_directional(lambda y: (sc(y) ** 2).sum(), x, tangent),
    )


def test_whole_pose_plan_circularharmonic_functorch_and_forward_ad(
    default_database, torch_device
):
    pose = _ubq(torch_device)
    cs = _make_constraint_set(torch_device, [_CIRCULAR_SPEC])
    sc = _render_constraint(
        default_database, torch_device, pose.replace(constraint_set=cs)
    )
    x = _detach(pose.coords)
    assert _assert_plan(sc, x, mask=PLAN_CONSTRAINT)._tail_f32[-4].tolist() == [4]

    _assert_vmap_batch(sc, x, 0.02 * x.sin(), check_inference=True)
    tangent = _unit_tangent(x, int(pose.block_coord_offset[0, 4]))
    expected = _fd_directional(sc, x, tangent)
    e_jvp, d_jvp = torch.func.jvp(sc, (x,), (tangent,))
    _close_e(e_jvp, sc(x))
    _close_g(d_jvp, expected, 1e-4)
    _close_g(
        (torch.func.jacrev(sc)(x).squeeze(0) * tangent).sum().unsqueeze(0),
        expected,
        1e-4,
    )
    _close_g(_dual_unpack(sc, x, tangent)[1], expected, 1e-4)


def test_whole_pose_plan_mixed_grad_of_jvp_preserves_constraint_curvature(
    default_database, torch_device
):
    pose, sc, _ = _render_harmonic_plan(default_database, torch_device, mixed=True)
    x = _detach(pose.coords)
    tangent = _unit_tangent(x)
    e_ref, g_ref = _eval_eager(sc, x)
    _assert_jvp(sc, x, tangent, e_ref, _dot(g_ref, tangent), d_atol=5e-4)
    _close_g(
        torch.func.grad(lambda tg: torch.func.jvp(sc, (x,), (tg,))[1].sum())(tangent),
        g_ref,
    )
    hvp_nonzero = _grad_jvp(sc, x, tangent)
    _, hvp_eager_mixed = _eval_hvp(sc, x, tangent, eager=True)

    w_zero = sc.weights.clone()
    w_zero[0, 0] = 0.0
    sc.weights = w_zero
    hvp_zero = _grad_jvp(sc, x, tangent)
    fd_hvp = _fd_directional(lambda y: _eval_grad(sc, y)[1], x, tangent)
    for got, want in (
        (hvp_nonzero, hvp_eager_mixed),
        (hvp_nonzero, fd_hvp),
        (hvp_zero, fd_hvp),
        (hvp_zero.norm(), _scalar_ref(8.4220628, x)),
    ):
        _close_g(got, want, 1e-4)


@pytest.mark.parametrize("empty_mode", ["none", "empty"])
def test_whole_pose_plan_empty_constraints_jacrev(
    empty_mode, default_database, torch_device
):
    pose = _ubq(torch_device)
    if empty_mode == "empty":
        pose = pose.replace(
            constraint_set=tmol.ConstraintSet.create_empty(
                n_poses=1, device=torch_device
            )
        )
    sc = _render_constraint(default_database, torch_device, pose)
    x = _detach(pose.coords)
    assert _assert_plan(sc, x, mask=PLAN_CONSTRAINT)._has_constraints is False

    jr = torch.func.jacrev(sc)(x)
    assert jr.shape == (1, *x.shape)
    assert_close(jr, torch.zeros_like(jr), rtol=0.0, atol=0.0)


def test_whole_pose_plan_weight_only_forward_ad(default_database, torch_device):
    pose_d = _plc(torch_device)
    sf_h = _constraint_sfxn(default_database, torch_device)
    sf_d = _sfxn(default_database, torch_device, (ScoreType.disulfide, 1.0))
    for pose, sf, movable in (
        (_harmonic_ubq(torch_device), sf_h, None),
        (pose_d, sf_d, None),
        (pose_d, sf_d, _half_movable(pose_d, torch_device)),
    ):
        sc = sf.render_whole_pose_scoring_module(pose, movable_blocks=movable)
        x = _detach(pose.coords)
        _assert_weight_forward_ad(sc, x, _eval_eager(sc, x)[0])


def test_constraint_plan_rejects_changed_coordinate_layout(
    default_database, torch_device
):
    pose = _harmonic_ubq(torch_device)
    scorer = _render_constraint(default_database, torch_device, pose)
    with pytest.raises(ValueError, match="coordinate.*shape"):
        scorer(torch.cat((pose.coords, pose.coords[:, :1]), dim=1))


def test_mixed_circular_constraint_hvp_matches_eager(default_database, torch_device):
    pose = _constrained_ubq(torch_device)
    scorer = _render_constraint(default_database, torch_device, pose)
    x = pose.coords.double().requires_grad_()
    direction = _sin_direction(x)
    assert 4 in _get_plan(scorer, x)._tail_f32[-4].tolist()
    _, reference = _eval_hvp(scorer, x, direction, eager=True)
    assert reference.norm() > 0
    assert_close(_eval_hvp(scorer, x, direction)[1], reference, rtol=1e-12, atol=1e-11)
    assert_close(_grad_jvp(scorer, x, direction), reference, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("mixed", [False, True])
def test_circular_and_harmonic_preserve_harmonic_curvature_and_vmap(
    mixed, default_database, torch_device
):
    pose = _ubq(torch_device)
    cs = _make_constraint_set(
        torch_device,
        [
            (ConstraintEnergyTerm.harmonic, _HARMONIC_ATOMS, ((1.0, 0.5),)),
            _CIRCULAR_SPEC,
        ],
    )
    sc = _render_constraint(
        default_database, torch_device, pose.replace(constraint_set=cs), mixed=mixed
    )
    x = _detach(pose.coords)
    tangent = _unit_tangent(x)
    _assert_plan(sc, x, mixed=mixed)

    g, hvp = _eval_hvp(sc, x, tangent)
    assert g.requires_grad
    _close_g(hvp.norm(), _scalar_ref(8.4220628, x), 1e-4)
    _close_g(_grad_jvp(sc, x, tangent), hvp, 1e-4)
    if not mixed:
        _assert_vmap_batch(sc, x, 0.02 * tangent)


@pytest.mark.parametrize("mixed", [False, True])
def test_forward_ad_through_constraint_params(mixed, default_database, torch_device):
    ad = _harmonic_ad_setup(default_database, torch_device, mixed=mixed)
    _, _, _, _, x, dx = ad
    _, _, primal, tangent_p, tangent_both = _assert_dual_param_render(ad)

    cs_primal, sc_primal = _render_ad_primal(ad)
    e_ref, g_ref = _eval_eager(sc_primal, x)
    _close_e(primal, e_ref)
    _close_d(tangent_both, tangent_p + _dot(g_ref, dx))
    _close_e(sc_primal(x), e_ref)
    assert sc_primal._whole_pose_plan is not None
    _assert_live_constraint_param_ad(
        ad, sc_primal, cs_primal, e_ref, g_ref, tangent_p, check_rev=True
    )


@pytest.mark.parametrize("use_movable", [False, True])
def test_whole_pose_plan_grad_of_weight_jvp_wrt_dw(
    use_movable, default_database, torch_device
):
    _, sc, x, w = _render_disulfide(default_database, torch_device, movable=use_movable)
    dw = torch.ones_like(w)

    def score_with_w(weights):
        with _with_weights(sc, weights):
            return sc(x)

    g_dw = torch.func.grad(lambda d: torch.func.jvp(score_with_w, (w,), (d,))[1].sum())(
        dw
    )
    expected = _eval_eager(sc, x)[0].reshape_as(dw)
    _close_g(g_dw, _scalar_ref([[-3.25716]], w), 1e-4)
    _close_e(g_dw, expected)

    dw_req = torch.ones_like(w, requires_grad=True)
    with _dual_weights(sc, w, dw_req):
        _, t_fad = fw_ad.unpack_dual(sc(x))
    (g_dw_fad,) = torch.autograd.grad(t_fad.sum(), dw_req)
    _close_e(g_dw_fad, expected)


def test_frozen_offset_cache_updates_on_inplace_dual_weight_tangent(
    default_database, torch_device
):
    _, sc, x, w = _render_disulfide(default_database, torch_device, movable=True)
    dw = torch.ones_like(w)
    with _dual_weights(sc, w, dw):
        _, t1 = fw_ad.unpack_dual(sc(x))
        dw.mul_(3.0)
        _, t2 = fw_ad.unpack_dual(sc(x))
    assert t1 is not None and t2 is not None
    assert_close(t2, 3.0 * t1, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("use_movable", [False, True])
def test_cuda_graph_bypasses_for_forward_ad_jvp_and_vmap(
    cuda_graph, use_movable, default_database, torch_device
):
    _require_cuda(torch_device)
    pose = _harmonic_ubq(torch_device)
    sc = _render_constraint(
        default_database,
        torch_device,
        pose,
        cuda_graph=cuda_graph,
        movable_blocks=_half_movable(pose, torch_device, use_movable),
    )
    x = _detach(pose.coords)
    tangent = _unit_tangent(x)
    e_ref, g_ref = _eval_eager(sc, x)
    expected_t = _dot(g_ref, tangent)

    _assert_jvp(sc, x, tangent, e_ref, expected_t)
    for req_grad, no_grad in ((False, False), (True, False), (True, True)):
        with torch.no_grad() if no_grad else torch.enable_grad():
            p_d, t_d = _dual_unpack(sc, _detach(x, requires_grad=req_grad), tangent)
        assert t_d is not None
        _close_e(p_d, e_ref)
        _close_g(t_d, expected_t, 1e-4)

    _assert_weight_forward_ad(sc, x, e_ref)
    _assert_vmap_batch(sc, x, 0.02 * tangent, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("use_movable", [False, True])
def test_cuda_graph_defers_capture_for_dual_constraint_params(
    cuda_graph, mixed, use_movable, default_database, torch_device
):
    _require_cuda(torch_device)
    ad = _harmonic_ad_setup(default_database, torch_device, mixed=mixed)
    pose, _, _, _, x, _ = ad
    mb = _half_movable(pose, torch_device, use_movable)
    e_ref, g_ref = _eval_eager(_render_ad_primal(ad, movable_blocks=mb)[1], x)
    sc, inner, _, _, _ = _assert_dual_param_render(
        ad, mb=mb, cuda_graph=cuda_graph, e_ref=e_ref, g_ref=g_ref
    )
    x_plain = _detach(x, requires_grad=True)
    e_plain = sc(x_plain)
    assert inner._deferred_cuda_graph_mode is None and inner._cuda_graphs
    _close_e(e_plain, e_ref)
    (g_plain,) = torch.autograd.grad(e_plain.sum(), x_plain)
    _close_g(g_plain, g_ref)
    with torch.no_grad():
        _close_e(sc(x), e_ref)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
def test_cuda_graph_bypasses_on_post_capture_constraint_params_replacement(
    cuda_graph, mixed, default_database, torch_device
):
    _require_cuda(torch_device)
    ad = _harmonic_ad_setup(default_database, torch_device, mixed=mixed)
    x = ad[4]
    cs, sc = _render_ad_primal(ad, cuda_graph=cuda_graph)
    assert sc._cuda_graphs and sc._constraint_param_snapshots
    e_ref, g_ref = _eval_eager(sc, x)
    _close_e(sc(x), e_ref)
    _assert_live_constraint_param_ad(
        ad,
        sc,
        cs,
        e_ref,
        g_ref,
        _scalar_ref([-22.4356], x),
        check_scalar=None if mixed else 1.08902,
        alt_first=True,
    )
