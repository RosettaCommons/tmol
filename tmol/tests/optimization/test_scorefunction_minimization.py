import attr
import pytest
import torch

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


def _ubq_pose(ubq_pdb, device, residue_end=None, **kwargs):
    return pose_stack_from_file(
        ubq_pdb,
        device=device,
        residue_end=residue_end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        **kwargs,
    )


def _ljlk_sfxn(database, device):
    sfxn = ScoreFunction(database, device=device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 0.8)
    return sfxn


def _all_kin_moves(pose):
    ff = FoldForest.reasonable_fold_forest(pose)
    mm = MoveMap.from_pose_stack(pose)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True
    return ff, mm


def _harmonic_pose(pose, device, atoms=None, params=None):
    if atoms is None:
        atoms = torch.tensor([[[0, 0, 1], [0, 1, 1]]], device=device)
    if params is None:
        params = torch.tensor([[3.8, 1.0]], device=device)
    cs = ConstraintSet.create_empty(device=device).add_constraints(
        ConstraintEnergyTerm.harmonic, atoms, params
    )
    return pose.replace(constraint_set=cs), cs


def _build_net(kind, pose, sfxn, ff, mm, *, cuda_graph=False):
    if kind == "cart":
        return CartesianSfxnNetwork(sfxn, pose, cuda_graph=cuda_graph)
    return _build_kinforest_network(pose, sfxn, ff, mm, cuda_graph=cuda_graph)


def _step_lbfgs(network, **opt_kwargs):
    optimizer = LBFGS_Armijo(network.parameters(), **opt_kwargs)

    def closure():
        optimizer.zero_grad()
        E = network().sum()
        E.backward()
        return E

    optimizer.step(closure)
    return optimizer


def _kin_network_inputs(ubq_pdb, default_database, torch_device):
    pose_stack = _ubq_pose(
        ubq_pdb, torch_device, residue_end=6, ligand_hydrogens="input"
    )
    sfxn = _ljlk_sfxn(default_database, torch_device)
    ff, mm = _all_kin_moves(pose_stack)
    return pose_stack, sfxn, ff, mm


def _score_and_gradient(network):
    network.masked_dofs.grad = None
    scores = network()
    scores.sum().backward()
    return scores.detach(), network.masked_dofs.grad.clone()


def test_minimizer_map_rejects_truncated_pose_width(monkeypatch):
    pose = extended_pose_stack_from_sequences("AA", device="cpu")
    kin = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))
    moves = MoveMap.from_pose_stack(pose)
    # Exercise the width check without allocating a large pose.
    monkeypatch.setattr(type(pose), "max_n_pose_atoms", pose.max_n_pose_atoms + 2**32)
    with pytest.raises((OverflowError, RuntimeError), match="minimizer map pose width"):
        MinimizerMap(pose, kin.kmd, moves)


def test_cart_minimize_w_pose_and_sfxn_smoke(ubq_pdb, default_database, torch_device):
    pose_stack1 = _ubq_pose(ubq_pdb, torch_device, residue_end=4)
    pose_stack5 = PoseStackBuilder.from_poses([pose_stack1] * 5, device=torch_device)
    sfxn = _ljlk_sfxn(default_database, torch_device)

    cart_sfxn_network = CartesianSfxnNetwork(sfxn, pose_stack5)
    E0 = cart_sfxn_network.whole_pose_scoring_module(
        cart_sfxn_network.full_coords
    ).sum()
    _step_lbfgs(cart_sfxn_network, lr=0.1, max_iter=20)
    E1 = cart_sfxn_network.whole_pose_scoring_module(
        cart_sfxn_network.full_coords
    ).sum()
    assert E1 < E0


def test_cart_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose_stack = _ubq_pose(ubq_pdb, torch_device, residue_end=4)
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    network = CartesianSfxnNetwork(
        sfxn,
        pose_stack,
        cuda_graph=("forward_backward" if torch_device.type == "cuda" else False),
    )

    # A cloned pose has independent connectivity storage; FastRelax packing
    # preserves these tensors within a ramp, so only that case is reusable.
    assert not network._reusable_for(sfxn, pose_stack.clone())

    updated_pose = attr.evolve(pose_stack, coords=pose_stack.coords + 0.01)
    assert network._reusable_for(sfxn, updated_pose)

    sfxn.set_weight(ScoreType.fa_ljatr, 0.5)
    assert network._reset(sfxn, updated_pose)
    actual = network()
    expected = CartesianSfxnNetwork(sfxn, updated_pose)()

    torch.testing.assert_close(network.full_coords, updated_pose.coords)
    torch.testing.assert_close(
        network.whole_pose_scoring_module.weights[:, 0], sfxn.weights_tensor()
    )
    torch.testing.assert_close(actual, expected)

    # Adding or removing a term changes the rendered module layout and must
    # force the caller to build a fresh network.
    sfxn.set_weight(ScoreType.fa_ljatr, 0.0)
    assert not network._reset(sfxn, updated_pose)


@pytest.mark.parametrize("kinematic", [False, True])
def test_reset_checks_the_original_layout(default_database, torch_device, kinematic):
    pose, other = (
        extended_pose_stack_from_sequences(seq, device=torch_device)
        for seq in ("LAA", "IAA")
    )
    assert pose.coords.shape == other.coords.shape
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.cart_lengths, 1)
    args = (
        (FoldForest.reasonable_fold_forest(pose), MoveMap.from_pose_stack(pose))
        if kinematic
        else ()
    )
    network = (
        _build_kinforest_network(pose, score, *args)
        if kinematic
        else CartesianSfxnNetwork(score, pose)
    )

    original = pose.block_type_ind
    pose.block_type_ind = other.block_type_ind.clone()
    assert not network._reset(score, pose, *args)

    # Packing can return equivalent indices in new storage. The renderer
    # still reads the original storage, even after a successful reset.
    pose.block_type_ind = original.clone()
    assert network._reset(score, pose, *args)
    original.copy_(other.block_type_ind)
    assert not network._reset(score, pose, *args)


@pytest.mark.parametrize("dense", [False, True])
def test_reset_checks_rendered_distances(default_database, torch_device, dense):
    pose = extended_pose_stack_from_sequences("LSV", device=torch_device)
    if dense:
        pose.inter_block_bondsep = pose.inter_block_bondsep.to_dense()
    score = ScoreFunction(default_database, device=torch_device)
    score.set_weight(ScoreType.fa_elec, 1)
    network = CartesianSfxnNetwork(score, pose)
    assert network._reset(score, pose)
    # The kernel reads compact distances even when the pose holds a dense table.
    pose.bondsep.fill_(6)
    assert not network._reset(score, pose)


def test_kin_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose_stack, sfxn, ff, mm = _kin_network_inputs(
        ubq_pdb, default_database, torch_device
    )
    network = _build_kinforest_network(
        pose_stack, sfxn, ff, mm, cuda_graph=torch_device.type == "cuda"
    )
    assert list(network.parameters()) == [network.masked_dofs]

    updated_pose = attr.evolve(pose_stack, coords=pose_stack.coords + 0.01)
    assert network._reusable_for(sfxn, updated_pose, ff, mm)

    sfxn.set_weight(ScoreType.fa_ljatr, 0.5)
    assert network._reset(sfxn, updated_pose, ff, mm)
    actual = _score_and_gradient(network)
    expected = _score_and_gradient(_build_kinforest_network(updated_pose, sfxn, ff, mm))

    torch.testing.assert_close(network.full_coords, updated_pose.coords)
    torch.testing.assert_close(actual[0], expected[0])
    # Gradients accumulate float32 contributions in a different order with the
    # CUDA graph than without it, so allow more than the default 1e-5.
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=1e-4)

    # A move-map edit changes the DOF mask and must force a rebuild.
    changed_mm = MoveMap.from_pose_stack(pose_stack)
    changed_mm.move_all_named_torsions = True
    assert not network._reset(sfxn, updated_pose, ff, changed_mm)


def test_direct_plan_warmup_fallback_joins_caller(
    ubq_pdb, default_database, torch_device, monkeypatch
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose, _, ff, mm = _kin_network_inputs(ubq_pdb, default_database, torch_device)
    score = beta2016_score_function(device=torch_device)
    network = _build_kinforest_network(pose, score, ff, mm, cuda_graph=True)
    assert network._use_direct_plan_cuda_graph
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    warmup = None
    waits = []
    wait_stream = torch.cuda.Stream.wait_stream

    def wait(self, other):
        waits.append((self, other, torch.cuda.current_stream()))
        return wait_stream(self, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", wait)

    def unavailable(dofs, *, for_graph_capture):
        nonlocal warmup
        warmup = torch.cuda.current_stream()
        dofs.zero_()
        return None

    monkeypatch.setattr(network, "_direct_eval_body", unavailable)
    with torch.cuda.stream(caller):
        assert not network._enable_direct_plan_cuda_graph(network._plan)
    assert warmup is not None and warmup != caller
    assert (caller, warmup, caller) in waits
    assert network._direct_cg is None


def test_kin_network_cuda_graph_matches_eager(ubq_pdb, default_database, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose_stack, sfxn, ff, mm = _kin_network_inputs(
        ubq_pdb, default_database, torch_device
    )
    graphed = _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph="both")
    eager = _build_kinforest_network(pose_stack, sfxn, ff, mm)
    assert set(graphed._cuda_graphs) == {"forward", "autograd"}

    generator = torch.Generator(device=torch_device).manual_seed(0)
    for _ in range(3):
        step = 0.02 * torch.randn(
            graphed.masked_dofs.shape, device=torch_device, generator=generator
        )
        with torch.no_grad():
            graphed.masked_dofs.add_(step)
            eager.masked_dofs.add_(step)
            # The graph always takes the weighted fused reduction, which
            # small eager calls skip; allow for its summation order.
            torch.testing.assert_close(graphed(), eager(), rtol=1e-5, atol=1e-3)

        graphed_scores, graphed_grad = _score_and_gradient(graphed)
        eager_scores, eager_grad = _score_and_gradient(eager)
        torch.testing.assert_close(graphed_scores, eager_scores, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(graphed_grad, eager_grad, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(graphed.full_coords, eager.full_coords)

    term = graphed.whole_pose_scoring_module.term_modules[0]
    with term.register_forward_hook(lambda m, args, out: out * 2):
        for grad in (True, False):
            with torch.set_grad_enabled(grad):
                torch.testing.assert_close(graphed(), 2 * eager())

    weights = graphed.whole_pose_scoring_module.weights.requires_grad_()
    (grad,) = torch.autograd.grad(graphed().sum(), weights)
    expected = eager.whole_pose_scoring_module.unweighted_scores(eager.full_coords)
    torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-3)

    replacement = torch.nn.Parameter(weights * 0.5)
    graphed.whole_pose_scoring_module.weights = replacement
    with torch.no_grad():
        torch.testing.assert_close(graphed(), 0.5 * eager(), rtol=1e-5, atol=1e-3)
    (grad,) = torch.autograd.grad(graphed().sum(), replacement)
    torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-3)


def test_kin_minimize_w_pose_and_sfxn_smoke(ubq_pdb, default_database, torch_device):
    pose_stack1 = _ubq_pose(ubq_pdb, torch_device)
    pose_stack5 = PoseStackBuilder.from_poses([pose_stack1] * 5, device=torch_device)
    sfxn = _ljlk_sfxn(default_database, torch_device)

    kin_module = PoseStackKinematicsModule(
        pose_stack5, FoldForest.reasonable_fold_forest(pose_stack5)
    )
    assert kin_module.kmd.forest.id.device == torch_device
    for scan in (kin_module.kmd.scan_data_fw, kin_module.kmd.scan_data_bw):
        assert scan.nodes.device == torch_device
        assert scan.scans.device == torch_device
        assert scan.gens.device == torch.device("cpu")

    kin_sfxn_network = KinForestSfxnNetwork(
        pose_stack=pose_stack5, score_function=sfxn, kin_module=kin_module
    )
    for attr_name in ("full_dofs", "masked_dofs", "full_coords", "flat_coords"):
        assert getattr(kin_sfxn_network, attr_name).device == torch_device

    E0 = kin_sfxn_network.whole_pose_scoring_module(kin_sfxn_network.full_coords).sum()
    _step_lbfgs(kin_sfxn_network, lr=0.1, max_iter=20)
    E1 = kin_sfxn_network.whole_pose_scoring_module(kin_sfxn_network.full_coords).sum()
    assert E1 < E0


@pytest.mark.parametrize("n_poses", [1, 3, 10, 30])
@pytest.mark.benchmark(group=["minimize_pose_stack"])
def test_minimize_w_pose_and_sfxn_benchmark(
    benchmark, ubq_pdb, default_database, torch_device, n_poses
):
    if torch_device == torch.device("cpu"):
        return

    pose_stack1 = _ubq_pose(ubq_pdb, torch_device)
    pose_stack = PoseStackBuilder.from_poses(
        [pose_stack1] * n_poses, device=torch_device
    )
    start_coords = pose_stack.coords.clone()
    sfxn = _ljlk_sfxn(default_database, torch_device)

    @benchmark
    def run():
        pose_stack.coords[:] = start_coords
        cart_sfxn_network = CartesianSfxnNetwork(sfxn, pose_stack)
        cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)
        _step_lbfgs(cart_sfxn_network, lr=0.1, max_iter=20)
        cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)

    run


def test_minimizer(ubq_pdb, torch_device):
    pose_stack = _ubq_pose(ubq_pdb, torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    sfxn.render_whole_pose_scoring_module(pose_stack)(pose_stack.coords)

    network = CartesianSfxnNetwork(sfxn, pose_stack)
    Estart = network().sum()
    _step_lbfgs(network, lr=0.1, max_iter=200)
    assert network().sum() < Estart


def _assert_cg_min_matches_eager(pose, sfxn, ff, mm, max_iter, cmin=None, kmin=None):
    c_cg = (
        cmin(pose, sfxn, optimizer_kwargs={"max_iter": max_iter})
        if cmin is not None
        else run_cart_min(
            pose, sfxn, optimizer_kwargs={"max_iter": max_iter}, cuda_graph=True
        )
    )
    c_eg = run_cart_min(
        pose, sfxn, optimizer_kwargs={"max_iter": max_iter}, cuda_graph=False
    )
    torch.testing.assert_close(c_cg.coords, c_eg.coords, atol=0, rtol=0)

    k_cg = (
        kmin(pose, sfxn, ff, mm, optimizer_kwargs={"max_iter": max_iter})
        if kmin is not None
        else run_kin_min(
            pose, sfxn, ff, mm, optimizer_kwargs={"max_iter": max_iter}, cuda_graph=True
        )
    )
    k_eg = run_kin_min(
        pose, sfxn, ff, mm, optimizer_kwargs={"max_iter": max_iter}, cuda_graph=False
    )
    torch.testing.assert_close(k_cg.coords, k_eg.coords, atol=0, rtol=0)


def test_extra_term_minimization_cuda_graph_matches_eager(disulfide_pdb, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose_stack = _ubq_pose(disulfide_pdb, torch_device)
    sfxn = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    ff, mm = _all_kin_moves(pose_stack)

    cart_net = CartesianSfxnNetwork(sfxn, pose_stack, cuda_graph=True)
    kin_net = _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph=True)
    assert (
        cart_net._use_outer_graph
        or cart_net.whole_pose_scoring_module._use_plan_cuda_graph
    )
    assert kin_net._use_direct_plan_cuda_graph
    assert len(list(cart_net.parameters())) == 1
    assert len(list(kin_net.parameters())) == 1

    _assert_cg_min_matches_eager(pose_stack, sfxn, ff, mm, max_iter=25)

    cmin, kmin = CartesianMinimizer(cuda_graph=True), KinematicMinimizer(
        cuda_graph=True
    )
    for rep_w in (0.2, 0.8):
        sfxn.set_weight(ScoreType.fa_ljrep, rep_w)
        _assert_cg_min_matches_eager(pose_stack, sfxn, ff, mm, 20, cmin, kmin)
    assert cmin.optimizer is not None and cmin.optimizer._outer_graph_cache is not None
    assert kmin.optimizer is not None and kmin.optimizer._outer_graph_cache is not None

    # Built-in constraints must capture outer graphs cleanly and match eager.
    constrained_pose, _ = _harmonic_pose(pose_stack, torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    cart_cs_net = CartesianSfxnNetwork(sfxn, constrained_pose, cuda_graph=True)
    kin_cs_net = _build_kinforest_network(
        constrained_pose, sfxn, ff, mm, cuda_graph=True
    )
    assert (
        cart_cs_net._use_outer_graph
        or cart_cs_net.whole_pose_scoring_module._use_plan_cuda_graph
    )
    assert kin_cs_net._use_direct_plan_cuda_graph
    cmin_cs = CartesianMinimizer(cuda_graph=True)
    kmin_cs = KinematicMinimizer(cuda_graph=True)
    _assert_cg_min_matches_eager(constrained_pose, sfxn, ff, mm, 20, cmin_cs, kmin_cs)
    assert (
        cmin_cs.optimizer is not None
        and cmin_cs.optimizer._outer_graph_cache is not None
    )
    assert (
        kmin_cs.optimizer is not None
        and kmin_cs.optimizer._outer_graph_cache is not None
    )


def test_cartesian_minimization_masked_coords_backward_hook(ubq_pdb, torch_device):
    pose_stack = _ubq_pose(ubq_pdb, torch_device, residue_end=4)
    sfxn = beta2016_score_function(device=torch_device)

    results = {}
    for use_cg in (False, True) if torch_device.type == "cuda" else (False,):
        net = CartesianSfxnNetwork(sfxn, pose_stack, cuda_graph=use_cg)
        calls = []

        def grad_hook(grad):
            calls.append(1)
            return grad * 0.5

        net.masked_coords.register_hook(grad_hook)
        _run_min(net, LBFGS_Armijo, {"max_iter": 10})
        assert len(calls) > 0
        results[use_cg] = (len(calls), net.masked_coords.detach().clone())

    if torch_device.type == "cuda":
        assert results[True][0] == results[False][0]
        torch.testing.assert_close(results[True][1], results[False][1], atol=0, rtol=0)


def test_stationary_objective_with_forward_hook_no_extra_calls(
    ubq_pdb, default_database, torch_device
):
    class StationaryModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Parameter(torch.zeros((4,), device=torch_device))
            self.n_segments = 1
            self.segment_ids = torch.zeros((4,), dtype=torch.long, device=torch_device)

        def forward(self):
            return (self.x * self.x).sum().unsqueeze(0)

        def pose_stack_from_dofs(self):
            return None

    mod = StationaryModule()
    mod_calls = []
    mod.register_forward_hook(lambda m, inp, out: mod_calls.append(1))
    _run_min(mod, LBFGS_Armijo, {"max_iter": 30})
    # Default patience=5 stops after 1 initial + 5 small-step evals (never 17 from batched poll).
    assert len(mod_calls) == 6

    pose_stack = _ubq_pose(ubq_pdb, torch_device, residue_end=4)
    zero_sfxn = ScoreFunction(default_database, device=torch_device)
    zero_sfxn.set_weight(ScoreType.fa_ljatr, 0.0)

    counts = {}
    for use_cg in (False, True) if torch_device.type == "cuda" else (False,):
        net = CartesianSfxnNetwork(zero_sfxn, pose_stack, cuda_graph=use_cg)
        calls = []
        net.register_forward_hook(lambda m, inp, out: calls.append(1))
        _run_min(net, LBFGS_Armijo, {"max_iter": 30})
        assert len(calls) == 6
        counts[use_cg] = len(calls)
    if torch_device.type == "cuda":
        assert counts[True] == counts[False]


def test_post_capture_weight_mutation_and_requires_grad(ubq_pdb, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    pose_stack, _ = _harmonic_pose(
        _ubq_pose(ubq_pdb, torch_device, residue_end=6), torch_device
    )
    sfxn = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    ff, mm = _all_kin_moves(pose_stack)

    for kind in ("cart", "kin"):
        net_cg = _build_net(kind, pose_stack, sfxn, ff, mm, cuda_graph=True)
        net_eg = _build_net(kind, pose_stack, sfxn, ff, mm, cuda_graph=False)

        # 1. Capture graph on initial weights.
        opt_cg, opt_eg = _ReusableLBFGSFactory(), _ReusableLBFGSFactory()
        _run_min(net_cg, opt_cg, {"max_iter": 20})
        _run_min(net_eg, opt_eg, {"max_iter": 20})
        assert opt_cg.optimizer is not None
        assert opt_cg.optimizer._outer_graph_cache is not None
        if kind == "kin":
            net_cg._direct_value_and_grad()
            assert net_cg._direct_cg is not None

        # 2. Replace weights with a plain Tensor (not Parameter) and mutate values.
        new_w = net_cg.whole_pose_scoring_module.weights.detach().clone() * 0.5
        net_cg.whole_pose_scoring_module.weights = new_w
        net_eg.whole_pose_scoring_module.weights = new_w.clone()
        _run_min(net_cg, opt_cg, {"max_iter": 20})
        _run_min(net_eg, opt_eg, {"max_iter": 20})
        torch.testing.assert_close(
            next(net_cg.parameters()), next(net_eg.parameters()), atol=0, rtol=0
        )

        # 3. Flip weights.requires_grad_(True) after capture -> must fall back to eager.
        for net in (net_cg, net_eg):
            net.whole_pose_scoring_module.weights.requires_grad_(True)
            net.whole_pose_scoring_module.weights.grad = None
        assert net_cg._direct_value_and_grad() is None
        _run_min(net_cg, opt_cg, {"max_iter": 2})
        _run_min(net_eg, opt_eg, {"max_iter": 2})
        assert net_cg.whole_pose_scoring_module.weights.grad is not None
        torch.testing.assert_close(
            net_cg.whole_pose_scoring_module.weights.grad,
            net_eg.whole_pose_scoring_module.weights.grad,
            atol=0,
            rtol=0,
        )


def test_mixed_plan_custom_python_callback_stays_eager(ubq_pdb, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    base_pose = _ubq_pose(ubq_pdb, torch_device, residue_end=6)
    sfxn = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    ff, mm = _all_kin_moves(base_pose)

    def make_pose_with_callback(counter):
        def custom_cb(atoms, params):
            counter.append(float(atoms[0, 0, 0].detach().item()))
            dist = torch.linalg.norm(atoms[:, 0] - atoms[:, 1], dim=-1)
            return ((dist - params[:, 0]) / params[:, 1]) ** 2

        cs = ConstraintSet.create_empty(device=torch_device).add_constraints(
            custom_cb,
            torch.tensor([[[0, 0, 1], [0, 1, 1]]], device=torch_device),
            torch.tensor([[3.8, 1.0]], device=torch_device),
        )
        return base_pose.replace(constraint_set=cs)

    cg_calls, eg_calls = [], []
    pose_cg, pose_eg = make_pose_with_callback(cg_calls), make_pose_with_callback(
        eg_calls
    )

    cart_net = CartesianSfxnNetwork(sfxn, pose_cg, cuda_graph=True)
    kin_net = _build_kinforest_network(pose_cg, sfxn, ff, mm, cuda_graph=True)
    assert not cart_net._use_outer_graph
    assert not cart_net.whole_pose_scoring_module._use_plan_cuda_graph
    assert not kin_net._use_direct_plan_cuda_graph

    for i, (runner, extra) in enumerate(((run_cart_min, ()), (run_kin_min, (ff, mm)))):
        if i:
            cg_calls.clear()
            eg_calls.clear()
        out_cg = runner(
            pose_cg, sfxn, *extra, optimizer_kwargs={"max_iter": 10}, cuda_graph=True
        )
        out_eg = runner(
            pose_eg, sfxn, *extra, optimizer_kwargs={"max_iter": 10}, cuda_graph=False
        )
        assert len(cg_calls) > 0 and len(cg_calls) == len(eg_calls)
        torch.testing.assert_close(out_cg.coords, out_eg.coords, atol=0, rtol=0)


def test_kinematic_graph_invalidates_on_same_storage_strided_constraint_params(
    ubq_pdb, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    base_pose = _ubq_pose(ubq_pdb, torch_device, residue_end=6)
    backing = torch.tensor([[3.8, 1.0], [2.5, 0.5], [10.0, 0.2]], device=torch_device)
    init_params, strided_params = backing[:2], backing[::2]
    assert init_params.data_ptr() == strided_params.data_ptr()
    assert init_params._version == strided_params._version
    assert init_params.stride() != strided_params.stride()

    atoms = torch.tensor(
        [[[0, 0, 1], [0, 1, 1]], [[0, 1, 1], [0, 2, 1]]], device=torch_device
    )
    pose_stack, cs = _harmonic_pose(
        base_pose, torch_device, atoms=atoms, params=init_params
    )
    object.__setattr__(cs, "constraint_params", init_params)
    sfxn = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    ff, mm = _all_kin_moves(pose_stack)

    net_cg = _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph=True)
    e0 = net_cg._direct_value_and_grad()
    assert e0 is not None and net_cg._direct_cg is not None
    old_graph = net_cg._direct_cg[0]

    # Swap to a same-storage, same-version, different-stride view on the live ConstraintSet.
    object.__setattr__(cs, "constraint_params", strided_params)
    e_cg = net_cg._direct_value_and_grad()
    assert net_cg._direct_cg is None or net_cg._direct_cg[0] is not old_graph
    if e_cg is None:
        e_cg, g_cg = _score_and_gradient(net_cg)
    else:
        g_cg = net_cg.masked_dofs.grad.clone()

    e_eg, g_eg = _score_and_gradient(
        _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph=False)
    )
    torch.testing.assert_close(e_cg, e_eg, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(g_cg, g_eg, atol=1e-4, rtol=1e-4)


def test_trainable_replacement_constraint_params_preserve_gradients(
    ubq_pdb, torch_device
):
    base_pose = _ubq_pose(ubq_pdb, torch_device, residue_end=6)
    sfxn = beta2016_score_function(ParameterDatabase.get_default(), device=torch_device)
    sfxn.set_weight(ScoreType.constraint, 1.0)
    ff, mm = _all_kin_moves(base_pose)
    use_cg = torch_device.type == "cuda"

    for kind in ("cart", "kin"):
        pose_cg, cs_cg = _harmonic_pose(base_pose, torch_device)
        pose_eg, cs_eg = _harmonic_pose(base_pose, torch_device)
        net_cg = _build_net(kind, pose_cg, sfxn, ff, mm, cuda_graph=use_cg)
        net_eg = _build_net(kind, pose_eg, sfxn, ff, mm, cuda_graph=False)

        if use_cg:
            assert net_cg._direct_value_and_grad() is not None

        trainable_cg = cs_cg.constraint_params.detach().clone().requires_grad_(True)
        trainable_eg = cs_eg.constraint_params.detach().clone().requires_grad_(True)
        object.__setattr__(cs_cg, "constraint_params", trainable_cg)
        object.__setattr__(cs_eg, "constraint_params", trainable_eg)

        assert net_cg._direct_value_and_grad() is None
        _run_min(net_cg, LBFGS_Armijo, {"max_iter": 2})
        _run_min(net_eg, LBFGS_Armijo, {"max_iter": 2})
        assert trainable_cg.grad is not None and torch.isfinite(trainable_cg.grad).all()
        assert trainable_cg.grad.abs().max().item() > 0.0
        torch.testing.assert_close(trainable_cg.grad, trainable_eg.grad, atol=0, rtol=0)


def test_stationary_network_subclass_override_forward_no_batched_poll(
    ubq_pdb, default_database, torch_device
):
    pose_stack = _ubq_pose(ubq_pdb, torch_device, residue_end=4)
    zero_sfxn = ScoreFunction(default_database, device=torch_device)
    zero_sfxn.set_weight(ScoreType.fa_ljatr, 0.0)

    class CountingCartNet(CartesianSfxnNetwork):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.forward_calls = 0

        def forward(self):
            self.forward_calls += 1
            return super().forward()

    for use_cg in (False, True) if torch_device.type == "cuda" else (False,):
        net = CountingCartNet(zero_sfxn, pose_stack, cuda_graph=use_cg)
        assert net._direct_value_and_grad() is None
        _run_min(net, LBFGS_Armijo, {"max_iter": 30})
        assert net.forward_calls == 6
