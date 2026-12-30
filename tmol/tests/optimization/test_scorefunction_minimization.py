import attr
import pytest
import torch
from torch.testing import assert_close

from tmol import (
    FoldForest,
    MoveMap,
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    pose_stack_from_file,
)
from tmol.database import ParameterDatabase
from tmol.kinematics import PoseStackKinematicsModule
from tmol.kinematics._kinematics import MinimizerMap
from tmol.optimization import KinForestSfxnNetwork
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import (
    CartesianMinimizer,
    CartesianSfxnNetwork,
    KinematicMinimizer,
    _ReusableLBFGSFactory,
    _build_kinforest_network,
    _run_min,
    run_cart_min,
    run_kin_min,
)
from tmol.score import ConstraintEnergyTerm
from tmol_core.pose.constraints import ConstraintSet


def _eq(a, b):
    assert_close(a, b, atol=0, rtol=0)


def _need_cuda(dev):
    if dev.type != "cuda":
        pytest.skip("CUDA graph test")


def _cg_modes(dev):
    return (False, True) if dev.type == "cuda" else (False,)


def _ubq(pdb, dev, end=None, n=None, **kw):
    p = pose_stack_from_file(
        pdb,
        device=dev,
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        **kw,
    )
    return p if n is None else PoseStackBuilder.from_poses([p] * n, device=dev)


def _sf(db, dev, **weights):
    sf = ScoreFunction(db, device=dev)
    for k, v in weights.items():
        sf.set_weight(ScoreType[k], v)
    return sf


def _ljlk(db, dev):
    return _sf(db, dev, fa_ljatr=1.0, fa_ljrep=0.55, fa_lk=0.8)


def _beta_cst(dev):
    sf = beta2016_score_function(ParameterDatabase.get_default(), device=dev)
    sf.set_weight(ScoreType.constraint, 1.0)
    return sf


def _moves(pose):
    ff, mm = FoldForest.reasonable_fold_forest(pose), MoveMap.from_pose_stack(pose)
    mm.move_all_jumps = mm.move_all_named_torsions = True
    return ff, mm


def _harmonic(pose, dev, atoms=None, params=None, fn=None):
    atoms = (
        torch.tensor([[[0, 0, 1], [0, 1, 1]]], device=dev) if atoms is None else atoms
    )
    params = torch.tensor([[3.8, 1.0]], device=dev) if params is None else params
    cs = ConstraintSet.create_empty(device=dev).add_constraints(
        ConstraintEnergyTerm.harmonic if fn is None else fn, atoms, params
    )
    return pose.replace(constraint_set=cs), cs


def _cst_setup(pdb, dev):
    base = _ubq(pdb, dev, 6)
    return base, _beta_cst(dev), *_moves(base)


def _net(kind, pose, sf, ff, mm, *, cg=False):
    return (
        CartesianSfxnNetwork(sf, pose, cuda_graph=cg)
        if kind == "cart"
        else _build_kinforest_network(pose, sf, ff, mm, cuda_graph=cg)
    )


def _min(net, iters, factory=LBFGS_Armijo):
    return _run_min(net, factory, {"max_iter": iters})


def _step(net, **kw):
    opt = LBFGS_Armijo(net.parameters(), **kw)

    def closure():
        opt.zero_grad()
        e = net().sum()
        e.backward()
        return e

    opt.step(closure)
    return opt


def _kin_in(pdb, db, dev):
    p = _ubq(pdb, dev, 6, ligand_hydrogens="input")
    return p, _ljlk(db, dev), *_moves(p)


def _val_grad(net):
    net.masked_dofs.grad = None
    s = net()
    s.sum().backward()
    return s.detach(), net.masked_dofs.grad.clone()


def _decreases(net, iters=20):
    e0 = net.whole_pose_scoring_module(net.full_coords).sum()
    _step(net, lr=0.1, max_iter=iters)
    assert net.whole_pose_scoring_module(net.full_coords).sum() < e0


def _cg_matches_eager(pose, sf, ff, mm, iters, cm=None, km=None):
    for m, run, ex in ((cm, run_cart_min, ()), (km, run_kin_min, (ff, mm))):
        cg_kw, eg_kw = {"max_iter": iters}, {"max_iter": iters}
        cg = (
            m(pose, sf, *ex, optimizer_kwargs=cg_kw)
            if m is not None
            else run(pose, sf, *ex, optimizer_kwargs=cg_kw, cuda_graph=True)
        )
        eg = run(pose, sf, *ex, optimizer_kwargs=eg_kw, cuda_graph=False)
        _eq(cg.coords, eg.coords)


def _capture_active(pose, sf, ff, mm, *, check_params=False):
    cn, kn = _net("cart", pose, sf, ff, mm, cg=True), _net(
        "kin", pose, sf, ff, mm, cg=True
    )
    assert cn._use_outer_graph or cn.whole_pose_scoring_module._use_plan_cuda_graph
    assert kn._use_direct_plan_cuda_graph
    if check_params:
        assert len(list(cn.parameters())) == len(list(kn.parameters())) == 1


def _outer_cached(*mins):
    assert all(
        m.optimizer is not None and m.optimizer._outer_graph_cache is not None
        for m in mins
    )


def test_minimizer_map_rejects_truncated_pose_width(monkeypatch):
    pose = extended_pose_stack_from_sequences("AA", device="cpu")
    kin = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))
    moves = MoveMap.from_pose_stack(pose)
    # Exercise the width check without allocating a large pose.
    monkeypatch.setattr(type(pose), "max_n_pose_atoms", pose.max_n_pose_atoms + 2**32)
    with pytest.raises((OverflowError, RuntimeError), match="minimizer map pose width"):
        MinimizerMap(pose, kin.kmd, moves)


def test_cart_minimize_w_pose_and_sfxn_smoke(ubq_pdb, default_database, torch_device):
    _decreases(
        CartesianSfxnNetwork(
            _ljlk(default_database, torch_device), _ubq(ubq_pdb, torch_device, 4, 5)
        )
    )


def test_cart_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq(ubq_pdb, torch_device, 4)
    sf = _sf(default_database, torch_device, fa_ljatr=1.0)
    net = CartesianSfxnNetwork(
        sf,
        pose,
        cuda_graph=("forward_backward" if torch_device.type == "cuda" else False),
    )
    # A cloned pose has independent connectivity storage; FastRelax packing
    # preserves these tensors within a ramp, so only that case is reusable.
    assert not net._reusable_for(sf, pose.clone())
    upd = attr.evolve(pose, coords=pose.coords + 0.01)
    assert net._reusable_for(sf, upd)
    sf.set_weight(ScoreType.fa_ljatr, 0.5)
    assert net._reset(sf, upd)
    assert_close(net(), CartesianSfxnNetwork(sf, upd)())
    assert_close(net.full_coords, upd.coords)
    assert_close(net.whole_pose_scoring_module.weights[:, 0], sf.weights_tensor())
    # Adding or removing a term changes the rendered module layout and must force rebuild.
    sf.set_weight(ScoreType.fa_ljatr, 0.0)
    assert not net._reset(sf, upd)


@pytest.mark.parametrize("kinematic", [False, True])
def test_reset_checks_the_original_layout(default_database, torch_device, kinematic):
    pose, other = (
        extended_pose_stack_from_sequences(s, device=torch_device)
        for s in ("LAA", "IAA")
    )
    assert pose.coords.shape == other.coords.shape
    sf = _sf(default_database, torch_device, cart_lengths=1)
    args = (
        (FoldForest.reasonable_fold_forest(pose), MoveMap.from_pose_stack(pose))
        if kinematic
        else ()
    )
    net = (
        _build_kinforest_network(pose, sf, *args)
        if kinematic
        else CartesianSfxnNetwork(sf, pose)
    )
    orig = pose.block_type_ind
    pose.block_type_ind = other.block_type_ind.clone()
    assert not net._reset(sf, pose, *args)
    # Packing can return equivalent indices in new storage. The renderer
    # still reads the original storage, even after a successful reset.
    pose.block_type_ind = orig.clone()
    assert net._reset(sf, pose, *args)
    orig.copy_(other.block_type_ind)
    assert not net._reset(sf, pose, *args)


@pytest.mark.parametrize("dense", [False, True])
def test_reset_checks_rendered_distances(default_database, torch_device, dense):
    pose = extended_pose_stack_from_sequences("LSV", device=torch_device)
    if dense:
        pose.inter_block_bondsep = pose.inter_block_bondsep.to_dense()
    sf = _sf(default_database, torch_device, fa_elec=1)
    net = CartesianSfxnNetwork(sf, pose)
    assert net._reset(sf, pose)
    # The kernel reads compact distances even when the pose holds a dense table.
    pose.bondsep.fill_(6)
    assert not net._reset(sf, pose)


def test_kin_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose, sf, ff, mm = _kin_in(ubq_pdb, default_database, torch_device)
    net = _build_kinforest_network(
        pose, sf, ff, mm, cuda_graph=torch_device.type == "cuda"
    )
    assert list(net.parameters()) == [net.masked_dofs]
    upd = attr.evolve(pose, coords=pose.coords + 0.01)
    assert net._reusable_for(sf, upd, ff, mm)
    sf.set_weight(ScoreType.fa_ljatr, 0.5)
    assert net._reset(sf, upd, ff, mm)
    act, exp = _val_grad(net), _val_grad(_build_kinforest_network(upd, sf, ff, mm))
    assert_close(net.full_coords, upd.coords)
    assert_close(act[0], exp[0])
    # Gradients accumulate float32 contributions in a different order with the
    # CUDA graph than without it, so allow more than the default 1e-5.
    assert_close(act[1], exp[1], rtol=1e-4, atol=1e-4)
    # A move-map edit changes the DOF mask and must force a rebuild.
    chg = MoveMap.from_pose_stack(pose)
    chg.move_all_named_torsions = True
    assert not net._reset(sf, upd, ff, chg)


def test_direct_plan_warmup_fallback_joins_caller(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    _need_cuda(torch_device)
    pose, _, ff, mm = _kin_in(ubq_pdb, default_database, torch_device)
    net = _build_kinforest_network(
        pose, beta2016_score_function(device=torch_device), ff, mm, cuda_graph=True
    )
    assert net._use_direct_plan_cuda_graph
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    warmup, waits, orig_wait = None, [], torch.cuda.Stream.wait_stream

    def wait(self, other):
        waits.append((self, other, torch.cuda.current_stream()))
        return orig_wait(self, other)

    def unavail(dofs, *, for_graph_capture):
        nonlocal warmup
        warmup = torch.cuda.current_stream()
        dofs.zero_()
        return None

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", wait)
    monkeypatch.setattr(net, "_direct_eval_body", unavail)
    with torch.cuda.stream(caller):
        assert not net._enable_direct_plan_cuda_graph(net._plan)
    assert warmup is not None and warmup != caller
    assert (caller, warmup, caller) in waits and net._direct_cg is None


def test_kin_network_cuda_graph_matches_eager(ubq_pdb, default_database, torch_device):
    _need_cuda(torch_device)
    pose, sf, ff, mm = _kin_in(ubq_pdb, default_database, torch_device)
    gr = _build_kinforest_network(pose, sf, ff, mm, cuda_graph="both")
    eg = _build_kinforest_network(pose, sf, ff, mm)
    assert set(gr._cuda_graphs) == {"forward", "autograd"}

    tol, gen = dict(rtol=1e-5, atol=1e-3), torch.Generator(
        device=torch_device
    ).manual_seed(0)
    for _ in range(3):
        step = 0.02 * torch.randn(
            gr.masked_dofs.shape, device=torch_device, generator=gen
        )
        with torch.no_grad():
            gr.masked_dofs.add_(step)
            eg.masked_dofs.add_(step)
            # The graph always takes the weighted fused reduction, which
            # small eager calls skip; allow for its summation order.
            assert_close(gr(), eg(), **tol)
        gs, gg = _val_grad(gr)
        es, eg_g = _val_grad(eg)
        assert_close(gs, es, **tol)
        assert_close(gg, eg_g, rtol=1e-4, atol=1e-3)
        assert_close(gr.full_coords, eg.full_coords)

    with gr.whole_pose_scoring_module.term_modules[0].register_forward_hook(
        lambda m, a, out: out * 2
    ):
        for g in (True, False):
            with torch.set_grad_enabled(g):
                assert_close(gr(), 2 * eg())

    w = gr.whole_pose_scoring_module.weights.requires_grad_()
    grad = torch.autograd.grad(gr().sum(), w)[0]
    exp = eg.whole_pose_scoring_module.unweighted_scores(eg.full_coords)
    assert_close(grad, exp, **tol)
    rep = torch.nn.Parameter(w * 0.5)
    gr.whole_pose_scoring_module.weights = rep
    with torch.no_grad():
        assert_close(gr(), 0.5 * eg(), **tol)
    assert_close(torch.autograd.grad(gr().sum(), rep)[0], exp, **tol)


def test_kin_minimize_w_pose_and_sfxn_smoke(ubq_pdb, default_database, torch_device):
    pose = _ubq(ubq_pdb, torch_device, n=5)
    kin = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))
    assert kin.kmd.forest.id.device == torch_device
    for scan in (kin.kmd.scan_data_fw, kin.kmd.scan_data_bw):
        assert scan.nodes.device == scan.scans.device == torch_device
        assert scan.gens.device == torch.device("cpu")
    net = KinForestSfxnNetwork(
        pose_stack=pose,
        score_function=_ljlk(default_database, torch_device),
        kin_module=kin,
    )
    assert all(
        getattr(net, k).device == torch_device
        for k in ("full_dofs", "masked_dofs", "full_coords", "flat_coords")
    )
    _decreases(net)


@pytest.mark.parametrize("n_poses", [1, 3, 10, 30])
@pytest.mark.benchmark(group=["minimize_pose_stack"])
def test_minimize_w_pose_and_sfxn_benchmark(
    benchmark, ubq_pdb, default_database, torch_device, n_poses
):
    if torch_device == torch.device("cpu"):
        return
    pose, sf = _ubq(ubq_pdb, torch_device, n=n_poses), _ljlk(
        default_database, torch_device
    )
    start = pose.coords.clone()

    @benchmark
    def run():
        pose.coords[:] = start
        net = CartesianSfxnNetwork(sf, pose)
        net.whole_pose_scoring_module(net.full_coords)
        _step(net, lr=0.1, max_iter=20)
        net.whole_pose_scoring_module(net.full_coords)

    run


def test_minimizer(ubq_pdb, torch_device):
    pose, sf = _ubq(ubq_pdb, torch_device), beta2016_score_function(device=torch_device)
    sf.render_whole_pose_scoring_module(pose)(pose.coords)
    net = CartesianSfxnNetwork(sf, pose)
    e0 = net().sum()
    _step(net, lr=0.1, max_iter=200)
    assert net().sum() < e0


def test_extra_term_minimization_cuda_graph_matches_eager(disulfide_pdb, torch_device):
    _need_cuda(torch_device)
    pose = _ubq(disulfide_pdb, torch_device)
    sf = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    ff, mm = _moves(pose)

    _capture_active(pose, sf, ff, mm, check_params=True)
    _cg_matches_eager(pose, sf, ff, mm, 25)
    cm, km = CartesianMinimizer(cuda_graph=True), KinematicMinimizer(cuda_graph=True)
    for w in (0.2, 0.8):
        sf.set_weight(ScoreType.fa_ljrep, w)
        _cg_matches_eager(pose, sf, ff, mm, 20, cm, km)
    _outer_cached(cm, km)

    # Built-in constraints must capture outer graphs cleanly and match eager.
    cp, _ = _harmonic(pose, torch_device)
    sf.set_weight(ScoreType.constraint, 1.0)
    _capture_active(cp, sf, ff, mm)
    cm2, km2 = CartesianMinimizer(cuda_graph=True), KinematicMinimizer(cuda_graph=True)
    _cg_matches_eager(cp, sf, ff, mm, 20, cm2, km2)
    _outer_cached(cm2, km2)


def test_cartesian_minimization_masked_coords_backward_hook(ubq_pdb, torch_device):
    pose, sf = _ubq(ubq_pdb, torch_device, 4), beta2016_score_function(
        device=torch_device
    )
    res = {}
    for cg in _cg_modes(torch_device):
        net, calls = CartesianSfxnNetwork(sf, pose, cuda_graph=cg), []

        def hook(g, calls=calls):
            calls.append(1)
            return g * 0.5

        net.masked_coords.register_hook(hook)
        _min(net, 10)
        assert len(calls) > 0
        res[cg] = (len(calls), net.masked_coords.detach().clone())
    if torch_device.type == "cuda":
        assert res[True][0] == res[False][0]
        _eq(res[True][1], res[False][1])


def test_stationary_objective_with_forward_hook_no_extra_calls(
    ubq_pdb, default_database, torch_device
):
    class Stationary(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Parameter(torch.zeros((4,), device=torch_device))
            self.n_segments = 1
            self.segment_ids = torch.zeros((4,), dtype=torch.long, device=torch_device)

        def forward(self):
            return (self.x * self.x).sum().unsqueeze(0)

        def pose_stack_from_dofs(self):
            return None

    mod, mcalls = Stationary(), []
    mod.register_forward_hook(lambda m, i, o: mcalls.append(1))
    _min(mod, 30)
    # Default patience=5 stops after 1 initial + 5 small-step evals (never 17 from batched poll).
    assert len(mcalls) == 6

    pose, zsf = _ubq(ubq_pdb, torch_device, 4), _sf(
        default_database, torch_device, fa_ljatr=0.0
    )
    counts = {}
    for cg in _cg_modes(torch_device):
        net, calls = CartesianSfxnNetwork(zsf, pose, cuda_graph=cg), []
        net.register_forward_hook(lambda m, i, o, calls=calls: calls.append(1))
        _min(net, 30)
        assert len(calls) == 6
        counts[cg] = len(calls)
    if torch_device.type == "cuda":
        assert counts[True] == counts[False]


def test_post_capture_weight_mutation_and_requires_grad(ubq_pdb, torch_device):
    _need_cuda(torch_device)
    base, sf, ff, mm = _cst_setup(ubq_pdb, torch_device)
    pose, _ = _harmonic(base, torch_device)
    for kind in ("cart", "kin"):
        nc, ne = (_net(kind, pose, sf, ff, mm, cg=c) for c in (True, False))
        oc, oe = _ReusableLBFGSFactory(), _ReusableLBFGSFactory()
        for n, o in ((nc, oc), (ne, oe)):
            _min(n, 20, o)
        _outer_cached(oc)
        if kind == "kin":
            nc._direct_value_and_grad()
            assert nc._direct_cg is not None

        # Replace weights with a plain Tensor (not Parameter) and mutate values.
        nw = nc.whole_pose_scoring_module.weights.detach().clone() * 0.5
        nc.whole_pose_scoring_module.weights, ne.whole_pose_scoring_module.weights = (
            nw,
            nw.clone(),
        )
        for n, o in ((nc, oc), (ne, oe)):
            _min(n, 20, o)
        _eq(next(nc.parameters()), next(ne.parameters()))

        # Flip weights.requires_grad_(True) after capture -> must fall back to eager.
        for n in (nc, ne):
            n.whole_pose_scoring_module.weights.requires_grad_(True)
            n.whole_pose_scoring_module.weights.grad = None
        assert nc._direct_value_and_grad() is None
        for n, o in ((nc, oc), (ne, oe)):
            _min(n, 2, o)
        wc = nc.whole_pose_scoring_module.weights.grad
        assert wc is not None
        _eq(wc, ne.whole_pose_scoring_module.weights.grad)


def test_mixed_plan_custom_python_callback_stays_eager(ubq_pdb, torch_device):
    _need_cuda(torch_device)
    base, sf, ff, mm = _cst_setup(ubq_pdb, torch_device)

    def make_pose(counter):
        def cb(atoms, params):
            counter.append(float(atoms[0, 0, 0].detach().item()))
            return (
                (torch.linalg.norm(atoms[:, 0] - atoms[:, 1], dim=-1) - params[:, 0])
                / params[:, 1]
            ) ** 2

        return _harmonic(base, torch_device, fn=cb)[0]

    cc, ec = [], []
    pc, pe = make_pose(cc), make_pose(ec)
    cn, kn = _net("cart", pc, sf, ff, mm, cg=True), _net("kin", pc, sf, ff, mm, cg=True)
    assert not (
        cn._use_outer_graph
        or cn.whole_pose_scoring_module._use_plan_cuda_graph
        or kn._use_direct_plan_cuda_graph
    )
    for i, (run, ex) in enumerate(((run_cart_min, ()), (run_kin_min, (ff, mm)))):
        if i:
            cc.clear()
            ec.clear()
        oc = run(pc, sf, *ex, optimizer_kwargs={"max_iter": 10}, cuda_graph=True)
        oe = run(pe, sf, *ex, optimizer_kwargs={"max_iter": 10}, cuda_graph=False)
        assert len(cc) > 0 and len(cc) == len(ec)
        _eq(oc.coords, oe.coords)


def test_kinematic_graph_invalidates_on_same_storage_strided_constraint_params(
    ubq_pdb, torch_device
):
    _need_cuda(torch_device)
    base, sf, ff, mm = _cst_setup(ubq_pdb, torch_device)
    buf = torch.tensor([[3.8, 1.0], [2.5, 0.5], [10.0, 0.2]], device=torch_device)
    p0, p1 = buf[:2], buf[::2]
    assert (
        p0.data_ptr() == p1.data_ptr()
        and p0._version == p1._version
        and p0.stride() != p1.stride()
    )
    atoms = torch.tensor(
        [[[0, 0, 1], [0, 1, 1]], [[0, 1, 1], [0, 2, 1]]], device=torch_device
    )
    pose, cs = _harmonic(base, torch_device, atoms=atoms, params=p0)
    object.__setattr__(cs, "constraint_params", p0)

    nc = _build_kinforest_network(pose, sf, ff, mm, cuda_graph=True)
    assert nc._direct_value_and_grad() is not None and nc._direct_cg is not None
    old = nc._direct_cg[0]
    # Swap to a same-storage, same-version, different-stride view on the live ConstraintSet.
    object.__setattr__(cs, "constraint_params", p1)
    ec = nc._direct_value_and_grad()
    assert nc._direct_cg is None or nc._direct_cg[0] is not old
    ec, gc = _val_grad(nc) if ec is None else (ec, nc.masked_dofs.grad.clone())
    ee, ge = _val_grad(_build_kinforest_network(pose, sf, ff, mm, cuda_graph=False))
    assert_close(ec, ee, atol=1e-4, rtol=1e-4)
    assert_close(gc, ge, atol=1e-4, rtol=1e-4)


def test_trainable_replacement_constraint_params_preserve_gradients(
    ubq_pdb, torch_device
):
    base, sf, ff, mm = _cst_setup(ubq_pdb, torch_device)
    cg = torch_device.type == "cuda"
    for kind in ("cart", "kin"):
        (pc, csc), (pe, cse) = _harmonic(base, torch_device), _harmonic(
            base, torch_device
        )
        nc, ne = _net(kind, pc, sf, ff, mm, cg=cg), _net(kind, pe, sf, ff, mm, cg=False)
        if cg:
            assert nc._direct_value_and_grad() is not None
        ts = []
        for cs in (csc, cse):
            t = cs.constraint_params.detach().clone().requires_grad_(True)
            object.__setattr__(cs, "constraint_params", t)
            ts.append(t)
        assert nc._direct_value_and_grad() is None
        for n in (nc, ne):
            _min(n, 2)
        tc, te = ts
        assert (
            tc.grad is not None
            and torch.isfinite(tc.grad).all()
            and tc.grad.abs().max().item() > 0.0
        )
        _eq(tc.grad, te.grad)


def test_stationary_network_subclass_override_forward_no_batched_poll(
    ubq_pdb, default_database, torch_device
):
    pose, zsf = _ubq(ubq_pdb, torch_device, 4), _sf(
        default_database, torch_device, fa_ljatr=0.0
    )

    class Counting(CartesianSfxnNetwork):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.forward_calls = 0

        def forward(self):
            self.forward_calls += 1
            return super().forward()

    for cg in _cg_modes(torch_device):
        net = Counting(zsf, pose, cuda_graph=cg)
        assert net._direct_value_and_grad() is None
        _min(net, 30)
        assert net.forward_calls == 6
