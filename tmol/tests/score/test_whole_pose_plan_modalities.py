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

_H_ATOMS = (((0, 0, 1), (0, 1, 1)),)
_CIRC = (
    ConstraintEnergyTerm.circularharmonic,
    (((0, 4, 0), (0, 4, 1), (0, 4, 2), (0, 5, 0)),),
    ((1.0, 0.3, 0.1),),
)
_F32, _F64 = torch.float32, torch.float64


def _pose(dev, rel="pdb/1ubq.pdb"):
    return pose_stack_from_file(DATA / rel, device=dev)


def _inner(sc):
    return sc._masked if isinstance(sc, FrozenContextScoringModule) else sc


def _plan(sc, c, *, mask=None, extra=None, mixed=None):
    p = _inner(sc)._get_whole_pose_plan(c)
    assert p is not None
    if mask is not None:
        assert p._term_mask == mask
    if extra is not None:
        assert p._extra_terms == () if extra == 0 else len(p._extra_terms) == extra
    if mixed is not None:
        assert p._mixed_higher_order is mixed
    return p


@contextmanager
def _eager(sc):
    inn = _inner(sc)
    saved = inn._whole_pose_plan, inn._whole_pose_plan_checked
    inn._whole_pose_plan, inn._whole_pose_plan_checked = None, True
    try:
        yield
    finally:
        inn._whole_pose_plan, inn._whole_pose_plan_checked = saved


@contextmanager
def _with_weights(sc, w):
    old, sc.weights = sc.weights, w
    try:
        yield
    finally:
        sc.weights = old


@contextmanager
def _dual_weights(sc, w, dw):
    with fw_ad.dual_level(), _with_weights(sc, fw_ad.make_dual(w, dw)):
        yield


def _detached(t, *, grad=False):
    return t.detach().clone().requires_grad_(grad)


def _close_energy(a, b):
    assert_close(a, b, rtol=1e-5, atol=1e-4)


def _close_grad(a, b, atol=5e-4, *, rtol=1e-4):
    assert_close(a, b, rtol=rtol, atol=atol)


def _eval(sc, c, *, eager=False):
    def run():
        x = _detached(c, grad=True)
        e = sc(x)
        (g,) = torch.autograd.grad(e.sum(), x)
        return e.detach(), g.detach()

    if eager:
        with _eager(sc):
            return run()
    return run()


def _hvp(sc, c, t, *, eager=False):
    def run():
        x = _detached(c, grad=True)
        (g,) = torch.autograd.grad(sc(x).sum(), x, create_graph=True)
        (hvp,) = torch.autograd.grad(g, x, t)
        return g, hvp

    if eager:
        with _eager(sc):
            return run()
    return run()


def _dot(g, t):
    return (g * t).sum(dim=(1, 2))


def _inplace_err(sc, c, mutate, *, create_graph=True):
    x = _detached(c, grad=True)
    e = sc(x)
    mutate()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(e.sum(), x, create_graph=create_graph)


def _grad_of_jvp(sc, c, t):
    return torch.func.grad(lambda y: torch.func.jvp(sc, (y,), (t,))[1].sum())(c)


def _parity(ep, gp, er, gr, dt):
    if dt == _F32:
        _close_energy(ep, er)
        _close_grad(gp, gr)
    else:
        assert_close(ep, er, rtol=1e-12, atol=1e-11)
        assert_close(gp, gr, rtol=1e-12, atol=1e-11)


def _half_movable_blocks(pose, dev, on=True):
    if not on:
        return None
    mb = torch.zeros((1, pose.max_n_blocks), dtype=torch.bool, device=dev)
    mb[0, : pose.max_n_blocks // 2] = True
    return mb


def _unit_tangent(c, idx=1):
    t = torch.zeros_like(c)
    t[0, idx, 0] = 1.0
    return t


def _req_cuda(dev):
    if dev.type != "cuda":
        pytest.skip("CUDA graph test requires CUDA")


def _scalar_like(v, ref):
    return torch.tensor(v, dtype=ref.dtype, device=ref.device)


def _finite_diff(fn, x, t, eps=1e-6):
    x64, t64 = x.double(), t.double()
    return ((fn(x64 + eps * t64) - fn(x64 - eps * t64)) / (2 * eps)).to(x.dtype)


def _assert_jvp(sc, x, t, er, ed, *, dr=1e-4, da=1e-4):
    ej, dj = torch.func.jvp(sc, (x,), (t,))
    _close_energy(ej, er)
    _close_grad(dj, ed, da, rtol=dr)


def _assert_vmap(sc, x, d, *, inf=False, clone_expected=False, **tol):
    b = torch.stack((x, x + d))
    exp = torch.stack([sc(s).clone() if clone_expected else sc(s) for s in b])
    assert_close(torch.func.vmap(sc)(b), exp, **tol)
    if inf:
        with torch.inference_mode():
            assert_close(torch.func.vmap(sc)(b.clone()), exp, **tol)


def _score_fn(db, dev, *ws, beta=False, pose=None, **kw):
    sf = (
        beta2016_score_function(param_db=db, device=dev)
        if beta
        else tmol.ScoreFunction(param_db=db, device=dev)
    )
    for st, w in ws:
        sf.set_weight(st, w)
    return sf if pose is None else sf.render_whole_pose_scoring_module(pose, **kw)


def _constraint_score_fn(db, dev, pose=None, *, mixed=False, **kw):
    ws = ((ScoreType.cart_lengths, 0.1),) if mixed else ()
    return _score_fn(db, dev, *ws, (ScoreType.constraint, 1.0), pose=pose, **kw)


def _constraint_set(dev, specs):
    cs = tmol.ConstraintSet.create_empty(n_poses=1, device=dev)
    for fn, atoms, ps in specs:
        a = torch.as_tensor(atoms, dtype=torch.int32, device=dev)
        p = ps if torch.is_tensor(ps) else torch.tensor(ps, dtype=_F32, device=dev)
        cs = cs.add_constraints(fn, a, p)
    return cs


def _harmonic_constraint_set(dev, ps=((1.0, 0.5),)):
    return _constraint_set(dev, [(ConstraintEnergyTerm.harmonic, _H_ATOMS, ps)])


def _harmonic_ubq(dev, ps=((1.0, 0.5),)):
    return _pose(dev).replace(constraint_set=_harmonic_constraint_set(dev, ps))


def _harmonic_plan(db, dev, *, mixed=False, ps=((1.0, 0.5),)):
    pose = _harmonic_ubq(dev, ps)
    sc = _constraint_score_fn(db, dev, pose, mixed=mixed)
    return pose, sc, _plan(sc, pose.coords, mixed=mixed)


def _constrained_ubq(dev, *, circ=True, full=True):
    pose = _pose(dev)
    tx, ty, tz = (
        float(v)
        for v in pose.coords[0, 1].detach() + torch.tensor([0.5, -0.3, 0.2], device=dev)
    )
    n, c = (None if full else 1), ConstraintEnergyTerm
    ba = tuple(((0, 0, 1), (0, j, 1)) for j in (1, 5, 15, 30))
    bp = (
        (5.0, 10.0, 0.5, 1.0),
        (1.0, 25.0, 0.5, 1.0),
        (1.0, 8.0, 40.0, 1.0),
        (1.0, 5.0, 0.5, 1.0),
    )
    specs = [
        (c.harmonic, (((0, 0, 1), (0, 10, 1)),), ((8.0, 0.5),)),
        (c.harmonic_angle, (((0, 1, 1), (0, 2, 1), (0, 3, 1)),), ((1.8, 0.2),)),
        (c.harmonic_coordinate, (((0, 0, 1),),), ((0.2, tx, ty, tz, 0.5),)),
        (c.bounded, ba[:n], bp[:n]),
        (
            c.coordinate_flatbottom,
            (((0, 2, 1),), ((0, 3, 1),))[:n],
            ((tx, ty, tz, 2.0, 0.1), (tx, ty, tz, 2.0, 100.0))[:n],
        ),
    ]
    if circ:
        specs.insert(4, _CIRC)
    return pose.replace(constraint_set=_constraint_set(dev, specs))


def _ad_setup(db, dev, *, mixed):
    pose = _pose(dev)
    p = torch.tensor([[1.0, 0.5]], dtype=_F32, device=dev)
    dp = torch.tensor([[1.0, 0.0]], dtype=_F32, device=dev)
    x = _detached(pose.coords)
    return pose, p, dp, _constraint_score_fn(db, dev, mixed=mixed), x, _unit_tangent(x)


def _ad_primal(ad, **kw):
    pose, p, _, sf, _, _ = ad
    cs = _harmonic_constraint_set(p.device, p)
    return cs, sf.render_whole_pose_scoring_module(
        pose.replace(constraint_set=cs), **kw
    )


def _disulfide(db, dev, *, mov=False):
    pose = _pose(dev, "pdb/3plc.pdb")
    sc = _score_fn(
        db,
        dev,
        (ScoreType.disulfide, 1.0),
        pose=pose,
        movable_blocks=_half_movable_blocks(pose, dev, mov),
    )
    return pose, sc, _detached(pose.coords), _detached(sc.weights)


def _assert_weight_forward_ad(sc, x, er):
    w = _detached(sc.weights)
    with _dual_weights(sc, w, torch.ones_like(w)):
        pr, tg = fw_ad.unpack_dual(sc(x))
    assert tg is not None
    _close_energy(pr, er)
    _close_energy(tg, er)


def _assert_parity(sc, c, dt=None, *, plan_first=False):
    dt = c.dtype if dt is None else dt
    a, b = (
        (_eval(sc, c), _eval(sc, c, eager=True))
        if plan_first
        else (_eval(sc, c, eager=True), _eval(sc, c))
    )
    (ep, gp), (er, gr) = (a, b) if plan_first else (b, a)
    _parity(ep, gp, er, gr, dt)
    return er, gr


def _assert_live_ad(
    ad, sc, cs, er, gr, edp, *, scalar=None, rev=False, alt_first=False
):
    pose, p, dp, sf, x, dx = ad
    eboth = edp + _dot(gr, dx)

    def live(params, cin=x):
        old = cs.constraint_params
        object.__setattr__(cs, "constraint_params", params)
        try:
            return sc(cin)
        finally:
            object.__setattr__(cs, "constraint_params", old)

    def alt():
        pa = torch.tensor([[2.5, 1.25]], dtype=_F32, device=x.device)
        ear, _ = _eval(
            sf.render_whole_pose_scoring_module(
                pose.replace(constraint_set=_harmonic_constraint_set(x.device, pa))
            ),
            x,
            eager=True,
        )
        if scalar is not None:
            _close_grad(ear, _scalar_like([scalar], x), 1e-4)
        ela = live(pa)
        _close_energy(ela, ear)
        assert not torch.allclose(ela, er)

    def jvp():
        _assert_jvp(live, p, dp, er, edp, da=1e-3)

    (alt if alt_first else jvp)()
    with fw_ad.dual_level():
        pd = fw_ad.make_dual(p, dp)
        ed, td = fw_ad.unpack_dual(live(pd))
        _, tb = fw_ad.unpack_dual(live(pd, fw_ad.make_dual(x, dx)))
    assert td is not None and tb is not None
    _close_energy(ed, er)
    _close_grad(td, edp, 1e-3)
    _close_grad(tb, eboth, 1e-3)
    if rev:
        pr = _detached(p, grad=True)
        (gp,) = torch.autograd.grad(live(pr).sum(), pr)
        _close_grad((gp * dp).sum().reshape_as(edp), edp, 1e-3)
    (jvp if alt_first else alt)()


def _dual_eval(fn, x, t):
    with fw_ad.dual_level():
        return fw_ad.unpack_dual(fn(fw_ad.make_dual(x, t)))


def _assert_dual_render(ad, *, mb=None, cg=False, er=None, gr=None):
    pose, p, dp, sf, x, dx = ad
    with fw_ad.dual_level():
        cs = _harmonic_constraint_set(x.device, fw_ad.make_dual(p, dp))
        sc = sf.render_whole_pose_scoring_module(
            pose.replace(constraint_set=cs), cuda_graph=cg, movable_blocks=mb
        )
        inn = _inner(sc)
        if cg:
            assert not inn._cuda_graphs
            assert inn._deferred_cuda_graph_mode == ("both" if cg is True else cg)
        pr, tp = fw_ad.unpack_dual(sc(x))
        assert tp is not None
        if er is not None:
            _close_energy(pr, er)
        _close_grad(tp, _scalar_like([-22.4356], x), 1e-3)
        _, tb = fw_ad.unpack_dual(sc(fw_ad.make_dual(x, dx)))
        assert tb is not None
        if gr is not None:
            _close_grad(tb, tp + _dot(gr, dx), 1e-3)
        if cg:
            assert not inn._cuda_graphs
    return sc, inn, pr, tp, tb


def _sin_dir(c):
    return torch.sin(
        torch.arange(c.numel(), device=c.device, dtype=c.dtype)
    ).reshape_as(c)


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
        pose, db = _constrained_ubq(torch_device), default_database
    else:
        pose, ctx = pose_stack_from_file(
            DATA / fixture_path,
            device=torch_device,
            prepare_ligands=prepare_ligands,
            optimize_hydrogens=False,
            return_context=True,
        )
        db = ctx.parameter_database
    sf = _score_fn(
        db,
        torch_device,
        *((ScoreType.constraint, 1.0),) if with_constraints else (),
        beta=True,
    )
    for mb in (
        (None, _half_movable_blocks(pose, torch_device)) if test_movable else (None,)
    ):
        sc = sf.render_whole_pose_scoring_module(pose, movable_blocks=mb)
        assert _plan(sc, pose.coords, extra=0)._term_mask & expected_bit
        for dt in (_F32, _F64):
            _assert_parity(sc, pose.coords.to(dtype=dt), dt)
        if torch_device.type == "cuda":
            assert sc.enable_plan_cuda_graph(pose.coords) is True
            er, gr = _assert_parity(sc, pose.coords, _F32, plan_first=True)
            scg = sf.render_whole_pose_scoring_module(
                pose, cuda_graph=True, movable_blocks=mb
            )
            assert len(_plan(scg, pose.coords)._vg_graphs) == 0
            _parity(*_eval(scg, pose.coords), er, gr, _F32)


def test_whole_pose_plan_constraint_weight_ramp_and_custom_fallback(
    default_database, torch_device
):
    pose = _constrained_ubq(torch_device)
    sf = _score_fn(
        default_database, torch_device, (ScoreType.constraint, 1.0), beta=True
    )
    sf._retain_zero_weight_terms = True
    sc = sf.render_whole_pose_scoring_module(pose)
    _plan(sc, pose.coords, extra=0)
    for wc in (1.0, 0.5, 0.0):
        w, row = sc.weights.clone(), 0
        for t in sc.term_modules:
            if "Constraint" in t.classname:
                w[row, 0] = wc
            row += t.n_score_types
        sc.weights = w
        _assert_parity(sc, pose.coords, _F32, plan_first=True)

    def custom_cst(atoms, params):
        return ((atoms[:, 0] - atoms[:, 1]) ** 2).sum(dim=-1) * params[:, 0]

    pc = _pose(torch_device).replace(
        constraint_set=_constraint_set(
            torch_device, [(custom_cst, _H_ATOMS, ((0.5,),))]
        )
    )
    scc = _score_fn(
        default_database, torch_device, (ScoreType.constraint, 1.0), beta=True, pose=pc
    )
    _plan(scc, pc.coords, extra=1)
    _assert_parity(scc, pc.coords, _F32)


@pytest.mark.parametrize("rswitch", [2.0, 1.2])
def test_whole_pose_plan_bounded_fp64_cutoff_and_tail(
    rswitch, default_database, torch_device
):
    pose = _pose(torch_device)
    c = pose.coords.to(dtype=_F64).clone()
    offs = [int(pose.block_coord_offset[0, i]) for i in range(4)]
    orig = c[0, offs[0] + 1].clone()
    for off, dx in zip(offs[1:], (1.15, 2.5, 1.08)):
        c[0, off + 1] = orig + _scalar_like([dx, 0.0, 0.0], c)
    atoms = tuple(((0, 0, 1), (0, i, 1)) for i in (1, 2, 3))
    cs = _constraint_set(
        torch_device,
        [(ConstraintEnergyTerm.bounded, atoms, ((0.5, 1.0, 0.3, rswitch),) * 3)],
    )
    sc = _constraint_score_fn(
        default_database, torch_device, pose.replace(constraint_set=cs)
    )
    _plan(sc, c, mask=PLAN_CONSTRAINT)
    _assert_parity(sc, c, _F64)


def test_whole_pose_plan_na_only_energy_tensor_plan(default_database, torch_device):
    pose = _pose(torch_device, "pdb/1bna.pdb")
    sf = _score_fn(
        default_database,
        torch_device,
        (ScoreType.na_torsion, 1.0),
        (ScoreType.na_torsion_well, 1.0),
    )
    er, gr = _eval(sf.render_whole_pose_scoring_module(pose), pose.coords, eager=True)
    bound = EnergyTensorPlan.from_pose(pose, scorer=sf, optimize_hydrogens=False).bind(
        device=torch_device, dtype=_F32
    )
    p = bound.scorer._whole_pose_plan
    assert p is not None and p._term_mask == PLAN_NA_TORSION and p._extra_terms == ()
    ret = {t.untyped_storage() for t in p._binding_tensors(bound.scorer.weights, _F32)}
    assert p._tail_f64_overrides
    assert all(t.untyped_storage() in ret for _, t in p._tail_f64_overrides)
    _parity(*_eval(bound.scorer, pose.coords), er, gr, _F32)


def test_whole_pose_plan_higher_order_derivatives_constraint(
    default_database, torch_device
):
    pose = _constrained_ubq(torch_device, circ=False, full=False)
    sc = _constraint_score_fn(default_database, torch_device, pose)
    _plan(sc, pose.coords, mask=PLAN_CONSTRAINT)
    c = pose.coords.to(dtype=_F64).detach()
    d = _sin_dir(c)
    d = d / d.norm()
    _, hv = _hvp(sc, c, d)
    _close_grad(
        hv, _finite_diff(lambda y: _eval(sc, y, eager=True)[1], c, d, eps=1e-5), 1e-4
    )
    assert hv.abs().max() > 0


def test_whole_pose_plan_mixed_constraint_higher_order_derivatives(
    default_database, torch_device
):
    pose, sc, p = _harmonic_plan(
        default_database, torch_device, mixed=True, ps=((1.1, 0.5),)
    )
    assert (p._term_mask & PLAN_CONSTRAINT) and (p._term_mask & ~PLAN_CONSTRAINT)
    tg = _unit_tangent(pose.coords, int(pose.block_coord_offset[0, 0]) + 1)
    gp, hp = _hvp(sc, pose.coords, tg)
    assert gp.requires_grad
    gr, hr = _hvp(sc, pose.coords, tg, eager=True)
    _close_grad(gp.detach(), gr.detach())
    assert_close(hp, hr, rtol=1e-5, atol=1e-5)
    _close_grad(hp.norm(), _scalar_like(8.13474776, pose.coords), 1e-4)


@pytest.mark.parametrize(
    "mode,expected_mask,create_graph",
    [("constraint", PLAN_CONSTRAINT, True), ("disulfide", PLAN_DISULFIDE, False)],
)
def test_whole_pose_plan_saved_weights_inplace_error(
    mode, expected_mask, create_graph, default_database, torch_device
):
    pose, st = (
        (_harmonic_ubq(torch_device, ((1.1, 0.5),)), ScoreType.constraint)
        if mode == "constraint"
        else (_pose(torch_device, "pdb/3plc.pdb"), ScoreType.disulfide)
    )
    sc = _score_fn(default_database, torch_device, (st, 1.0), pose=pose)
    _plan(sc, pose.coords, mask=expected_mask)
    _inplace_err(
        sc, pose.coords, lambda: sc.weights.mul_(2.0), create_graph=create_graph
    )


def test_whole_pose_plan_functorch_jvp_and_jacrev(default_database, torch_device):
    pose = _harmonic_ubq(torch_device)
    x = _detached(pose.coords)
    tg = _unit_tangent(x)
    for mixed in (False, True):
        sc = _constraint_score_fn(default_database, torch_device, pose, mixed=mixed)
        _plan(
            sc,
            x,
            mixed=True if mixed else None,
            mask=None if mixed else PLAN_CONSTRAINT,
        )
        ej, dj = torch.func.jvp(sc, (x,), (tg,))
        er, gr = _eval(sc, x, eager=True)
        _close_energy(ej, er)
        if mixed:
            _close_grad(dj, _dot(gr, tg), 5e-4)
        else:
            _close_grad(dj, _scalar_like([-3.4439628], x), 1e-5, rtol=1e-5)
            assert_close(_dual_eval(sc, x, tg)[1], dj, rtol=1e-5, atol=1e-5)
        _close_grad(torch.func.jacrev(sc)(x).squeeze(0), gr)


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_saved_constraint_params_inplace_error(
    mixed, default_database, torch_device
):
    pose, sc, _ = _harmonic_plan(default_database, torch_device, mixed=mixed)
    _inplace_err(
        sc, pose.coords, lambda: pose.constraint_set.constraint_params[:, 1].mul_(2.0)
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_whole_pose_plan_higher_order_coord_hook_fires_once(
    mixed, default_database, torch_device
):
    pose, sc, _ = _harmonic_plan(default_database, torch_device, mixed=mixed)
    tg, c, calls = _unit_tangent(pose.coords), _detached(pose.coords, grad=True), [0]

    def hook(grad):
        calls[0] += 1
        return 2.0 * grad

    c.register_hook(hook)
    (gp,) = torch.autograd.grad(sc(c).sum(), c, create_graph=True)
    c1 = calls[0]
    (hp,) = torch.autograd.grad(gp, c, tg)
    gr, hr = _hvp(sc, pose.coords, tg, eager=True)
    assert c1 == 1 and calls[0] == 2
    _close_grad(gp.detach(), 2.0 * gr.detach())
    _close_grad(hp.detach(), 4.0 * hr.detach())
    if not mixed:
        _close_grad(gp.detach().norm(), _scalar_like(63.45750, gp), 1e-4)


def test_whole_pose_plan_constraint_ref_functorch(default_database, torch_device):
    pose = _harmonic_ubq(torch_device)
    sc = _score_fn(
        default_database,
        torch_device,
        (ScoreType.constraint, 1.0),
        (ScoreType.ref, 1.0),
        pose=pose,
    )
    x = _detached(pose.coords)
    assert _plan(sc, x, mask=PLAN_CONSTRAINT)._ref_per_pose is not None
    tg, ed = _unit_tangent(x), sc(x)
    er, gr = _eval(sc, x, eager=True)
    ej, dj = torch.func.jvp(sc, (x,), (tg,))
    ev = torch.func.vmap(sc)(x.unsqueeze(0))
    _close_energy(ed, er)
    _close_energy(ej, ed)
    _close_energy(ev.squeeze(0), ed)
    _close_grad(dj, _dot(gr, tg), 1e-4)
    gsq = torch.func.grad(lambda y: (sc(y) ** 2).sum())(x)
    _close_grad(
        (gsq * tg).sum(), _finite_diff(lambda y: (sc(y) ** 2).sum(), x, tg), 1e-3
    )


def test_whole_pose_plan_circularharmonic_functorch_and_forward_ad(
    default_database, torch_device
):
    pose = _pose(torch_device)
    cs = _constraint_set(torch_device, [_CIRC])
    sc = _constraint_score_fn(
        default_database, torch_device, pose.replace(constraint_set=cs)
    )
    x = _detached(pose.coords)
    assert _plan(sc, x, mask=PLAN_CONSTRAINT)._tail_f32[-4].tolist() == [4]
    _assert_vmap(sc, x, 0.02 * x.sin(), inf=True)
    tg = _unit_tangent(x, int(pose.block_coord_offset[0, 4]))
    exp = _finite_diff(sc, x, tg)
    ej, dj = torch.func.jvp(sc, (x,), (tg,))
    _close_energy(ej, sc(x))
    _close_grad(dj, exp, 1e-4)
    _close_grad(
        (torch.func.jacrev(sc)(x).squeeze(0) * tg).sum().unsqueeze(0), exp, 1e-4
    )
    _close_grad(_dual_eval(sc, x, tg)[1], exp, 1e-4)


def test_whole_pose_plan_mixed_grad_of_jvp_preserves_constraint_curvature(
    default_database, torch_device
):
    pose, sc, _ = _harmonic_plan(default_database, torch_device, mixed=True)
    x = _detached(pose.coords)
    tg = _unit_tangent(x)
    er, gr = _eval(sc, x, eager=True)
    _assert_jvp(sc, x, tg, er, _dot(gr, tg), da=5e-4)
    _close_grad(
        torch.func.grad(lambda d: torch.func.jvp(sc, (x,), (d,))[1].sum())(tg), gr
    )
    h_nz, (_, h_eag) = _grad_of_jvp(sc, x, tg), _hvp(sc, x, tg, eager=True)
    wz = sc.weights.clone()
    wz[0, 0] = 0.0
    sc.weights = wz
    h_z, fd_h = _grad_of_jvp(sc, x, tg), _finite_diff(lambda y: _eval(sc, y)[1], x, tg)
    for got, want in (
        (h_nz, h_eag),
        (h_nz, fd_h),
        (h_z, fd_h),
        (h_z.norm(), _scalar_like(8.4220628, x)),
    ):
        _close_grad(got, want, 1e-4)


@pytest.mark.parametrize("empty_mode", ["none", "empty"])
def test_whole_pose_plan_empty_constraints_jacrev(
    empty_mode, default_database, torch_device
):
    pose = _pose(torch_device)
    if empty_mode == "empty":
        pose = pose.replace(
            constraint_set=tmol.ConstraintSet.create_empty(
                n_poses=1, device=torch_device
            )
        )
    sc, x = _constraint_score_fn(default_database, torch_device, pose), _detached(
        pose.coords
    )
    assert _plan(sc, x, mask=PLAN_CONSTRAINT)._has_constraints is False
    jr = torch.func.jacrev(sc)(x)
    assert jr.shape == (1, *x.shape)
    assert_close(jr, torch.zeros_like(jr), rtol=0.0, atol=0.0)


def test_whole_pose_plan_weight_only_forward_ad(default_database, torch_device):
    pd = _pose(torch_device, "pdb/3plc.pdb")
    sfh, sfd = _constraint_score_fn(default_database, torch_device), _score_fn(
        default_database, torch_device, (ScoreType.disulfide, 1.0)
    )
    for pose, sf, mb in (
        (_harmonic_ubq(torch_device), sfh, None),
        (pd, sfd, None),
        (pd, sfd, _half_movable_blocks(pd, torch_device)),
    ):
        sc, x = sf.render_whole_pose_scoring_module(pose, movable_blocks=mb), _detached(
            pose.coords
        )
        _assert_weight_forward_ad(sc, x, _eval(sc, x, eager=True)[0])


def test_constraint_plan_rejects_changed_coordinate_layout(
    default_database, torch_device
):
    pose = _harmonic_ubq(torch_device)
    sc = _constraint_score_fn(default_database, torch_device, pose)
    with pytest.raises(ValueError, match="coordinate.*shape"):
        sc(torch.cat((pose.coords, pose.coords[:, :1]), dim=1))


def test_mixed_circular_constraint_hvp_matches_eager(default_database, torch_device):
    pose = _constrained_ubq(torch_device)
    sc, x = (
        _constraint_score_fn(default_database, torch_device, pose),
        pose.coords.double().requires_grad_(),
    )
    d = _sin_dir(x)
    assert 4 in _plan(sc, x)._tail_f32[-4].tolist()
    _, ref = _hvp(sc, x, d, eager=True)
    assert ref.norm() > 0
    assert_close(_hvp(sc, x, d)[1], ref, rtol=1e-12, atol=1e-11)
    assert_close(_grad_of_jvp(sc, x, d), ref, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("mixed", [False, True])
def test_circular_and_harmonic_preserve_harmonic_curvature_and_vmap(
    mixed, default_database, torch_device
):
    pose = _pose(torch_device)
    cs = _constraint_set(
        torch_device, [(ConstraintEnergyTerm.harmonic, _H_ATOMS, ((1.0, 0.5),)), _CIRC]
    )
    sc = _constraint_score_fn(
        default_database, torch_device, pose.replace(constraint_set=cs), mixed=mixed
    )
    x = _detached(pose.coords)
    tg = _unit_tangent(x)
    _plan(sc, x, mixed=mixed)
    g, hv = _hvp(sc, x, tg)
    assert g.requires_grad
    _close_grad(hv.norm(), _scalar_like(8.4220628, x), 1e-4)
    _close_grad(_grad_of_jvp(sc, x, tg), hv, 1e-4)
    if not mixed:
        _assert_vmap(sc, x, 0.02 * tg)


@pytest.mark.parametrize("mixed", [False, True])
def test_forward_ad_through_constraint_params(mixed, default_database, torch_device):
    ad = _ad_setup(default_database, torch_device, mixed=mixed)
    _, _, _, _, x, dx = ad
    _, _, pr, tp, tb = _assert_dual_render(ad)
    csp, scp = _ad_primal(ad)
    er, gr = _eval(scp, x, eager=True)
    _close_energy(pr, er)
    _close_grad(tb, tp + _dot(gr, dx), 1e-3)
    _close_energy(scp(x), er)
    assert scp._whole_pose_plan is not None
    _assert_live_ad(ad, scp, csp, er, gr, tp, rev=True)


@pytest.mark.parametrize("use_movable", [False, True])
def test_whole_pose_plan_grad_of_weight_jvp_wrt_dw(
    use_movable, default_database, torch_device
):
    _, sc, x, w = _disulfide(default_database, torch_device, mov=use_movable)
    dw = torch.ones_like(w)

    def sw(ws):
        with _with_weights(sc, ws):
            return sc(x)

    gdw = torch.func.grad(lambda d: torch.func.jvp(sw, (w,), (d,))[1].sum())(dw)
    exp = _eval(sc, x, eager=True)[0].reshape_as(dw)
    _close_grad(gdw, _scalar_like([[-3.25716]], w), 1e-4)
    _close_energy(gdw, exp)
    dwr = torch.ones_like(w, requires_grad=True)
    with _dual_weights(sc, w, dwr):
        _, tf = fw_ad.unpack_dual(sc(x))
    (g_dw_fad,) = torch.autograd.grad(tf.sum(), dwr)
    _close_energy(g_dw_fad, exp)


def test_frozen_offset_cache_updates_on_inplace_dual_weight_tangent(
    default_database, torch_device
):
    _, sc, x, w = _disulfide(default_database, torch_device, mov=True)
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
    _req_cuda(torch_device)
    pose = _harmonic_ubq(torch_device)
    sc = _constraint_score_fn(
        default_database,
        torch_device,
        pose,
        cuda_graph=cuda_graph,
        movable_blocks=_half_movable_blocks(pose, torch_device, use_movable),
    )
    x = _detached(pose.coords)
    tg = _unit_tangent(x)
    er, gr = _eval(sc, x, eager=True)
    et = _dot(gr, tg)
    _assert_jvp(sc, x, tg, er, et)
    for rg, ng in ((False, False), (True, False), (True, True)):
        with torch.no_grad() if ng else torch.enable_grad():
            pd, td = _dual_eval(sc, _detached(x, grad=rg), tg)
        assert td is not None
        _close_energy(pd, er)
        _close_grad(td, et, 1e-4)
    _assert_weight_forward_ad(sc, x, er)
    _assert_vmap(sc, x, 0.02 * tg, clone_expected=True, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("use_movable", [False, True])
def test_cuda_graph_defers_capture_for_dual_constraint_params(
    cuda_graph, mixed, use_movable, default_database, torch_device
):
    _req_cuda(torch_device)
    ad = _ad_setup(default_database, torch_device, mixed=mixed)
    pose, _, _, _, x, _ = ad
    mb = _half_movable_blocks(pose, torch_device, use_movable)
    er, gr = _eval(_ad_primal(ad, movable_blocks=mb)[1], x, eager=True)
    sc, inn, _, _, _ = _assert_dual_render(ad, mb=mb, cg=cuda_graph, er=er, gr=gr)
    xp = _detached(x, grad=True)
    ep = sc(xp)
    assert inn._deferred_cuda_graph_mode is None and inn._cuda_graphs
    _close_energy(ep, er)
    (g_plain,) = torch.autograd.grad(ep.sum(), xp)
    _close_grad(g_plain, gr)
    with torch.no_grad():
        _close_energy(sc(x), er)


@pytest.mark.parametrize("cuda_graph", [True, "forward", "forward_backward"])
@pytest.mark.parametrize("mixed", [False, True])
def test_cuda_graph_bypasses_on_post_capture_constraint_params_replacement(
    cuda_graph, mixed, default_database, torch_device
):
    _req_cuda(torch_device)
    ad = _ad_setup(default_database, torch_device, mixed=mixed)
    _, _, _, _, x, _ = ad
    cs, sc = _ad_primal(ad, cuda_graph=cuda_graph)
    assert sc._cuda_graphs and sc._constraint_param_snapshots
    er, gr = _eval(sc, x, eager=True)
    _close_energy(sc(x), er)
    _assert_live_ad(
        ad,
        sc,
        cs,
        er,
        gr,
        _scalar_like([-22.4356], x),
        scalar=None if mixed else 1.08902,
        alt_first=True,
    )
