import attr
import pytest
import torch

from tmol import (
    pose_stack_from_file,
    PoseStackBuilder,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    FoldForest,
    MoveMap,
)
from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import CartesianSfxnNetwork
from tmol.optimization import KinForestSfxnNetwork
from tmol.optimization._minimizers import _build_kinforest_network
from tmol.kinematics import PoseStackKinematicsModule


def test_minimizer_map_rejects_truncated_pose_width(monkeypatch):
    from tmol.kinematics._kinematics import MinimizerMap

    pose = extended_pose_stack_from_sequences("AA", device="cpu")
    kin = PoseStackKinematicsModule(pose, FoldForest.reasonable_fold_forest(pose))
    moves = MoveMap.from_pose_stack(pose)
    # Exercise the width check without allocating a large pose.
    monkeypatch.setattr(type(pose), "max_n_pose_atoms", pose.max_n_pose_atoms + 2**32)
    with pytest.raises((OverflowError, RuntimeError), match="minimizer map pose width"):
        MinimizerMap(pose, kin.kmd, moves)


def test_cart_minimize_w_pose_and_sfxn_smoke(ubq_pdb, default_database, torch_device):
    pose_stack1 = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=4,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose_stack5 = PoseStackBuilder.from_poses([pose_stack1] * 5, device=torch_device)

    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 0.8)

    cart_sfxn_network = CartesianSfxnNetwork(sfxn, pose_stack5)
    optimizer = LBFGS_Armijo(cart_sfxn_network.parameters(), lr=0.1, max_iter=20)

    E0 = cart_sfxn_network.whole_pose_scoring_module(
        cart_sfxn_network.full_coords
    ).sum()

    def closure():
        optimizer.zero_grad()
        E = cart_sfxn_network().sum()
        E.backward()
        return E

    optimizer.step(closure)

    E1 = cart_sfxn_network.whole_pose_scoring_module(
        cart_sfxn_network.full_coords
    ).sum()
    assert E1 < E0


def test_cart_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=4,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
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
    expected_network = CartesianSfxnNetwork(sfxn, updated_pose)
    expected = expected_network()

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
    args = ()
    if kinematic:
        args = FoldForest.reasonable_fold_forest(pose), MoveMap.from_pose_stack(pose)
        network = _build_kinforest_network(pose, score, *args)
    else:
        network = CartesianSfxnNetwork(score, pose)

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


def _kin_network_inputs(ubq_pdb, default_database, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=6,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        ligand_hydrogens="input",
    )
    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 0.8)
    ff = FoldForest.reasonable_fold_forest(pose_stack)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True
    return pose_stack, sfxn, ff, mm


def _score_and_gradient(network):
    network.masked_dofs.grad = None
    scores = network()
    scores.sum().backward()
    return scores.detach(), network.masked_dofs.grad.clone()


def test_kin_network_reset_reuses_topology_and_updates_weights(
    ubq_pdb, default_database, torch_device
):
    pose_stack, sfxn, ff, mm = _kin_network_inputs(
        ubq_pdb, default_database, torch_device
    )
    network = _build_kinforest_network(
        pose_stack, sfxn, ff, mm, cuda_graph=torch_device.type == "cuda"
    )
    assert [p for p in network.parameters()] == [network.masked_dofs]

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


def test_kin_network_cuda_graph_matches_eager(ubq_pdb, default_database, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    device = torch_device
    pose_stack, sfxn, ff, mm = _kin_network_inputs(ubq_pdb, default_database, device)
    graphed = _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph="both")
    eager = _build_kinforest_network(pose_stack, sfxn, ff, mm)
    assert set(graphed._cuda_graphs) == {"forward", "autograd"}

    generator = torch.Generator(device=device).manual_seed(0)
    for _ in range(3):
        step = 0.02 * torch.randn(
            graphed.masked_dofs.shape, device=device, generator=generator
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
    pose_stack1 = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose_stack5 = PoseStackBuilder.from_poses([pose_stack1] * 5, device=torch_device)

    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 0.8)

    kin_module = PoseStackKinematicsModule(
        pose_stack5, FoldForest.reasonable_fold_forest(pose_stack5)
    )

    assert kin_module.kmd.forest.id.device == torch_device
    assert kin_module.kmd.scan_data_fw.nodes.device == torch_device
    assert kin_module.kmd.scan_data_fw.scans.device == torch_device
    assert kin_module.kmd.scan_data_fw.gens.device == torch.device("cpu")
    assert kin_module.kmd.scan_data_bw.nodes.device == torch_device
    assert kin_module.kmd.scan_data_bw.scans.device == torch_device
    assert kin_module.kmd.scan_data_bw.gens.device == torch.device("cpu")

    kin_sfxn_network = KinForestSfxnNetwork(
        pose_stack=pose_stack5, score_function=sfxn, kin_module=kin_module
    )
    assert kin_sfxn_network.full_dofs.device == torch_device
    assert kin_sfxn_network.masked_dofs.device == torch_device
    assert kin_sfxn_network.full_coords.device == torch_device
    assert kin_sfxn_network.flat_coords.device == torch_device

    optimizer = LBFGS_Armijo(kin_sfxn_network.parameters(), lr=0.1, max_iter=20)

    E0 = kin_sfxn_network.whole_pose_scoring_module(kin_sfxn_network.full_coords).sum()

    def closure():
        optimizer.zero_grad()
        E = kin_sfxn_network().sum()
        E.backward()
        return E

    optimizer.step(closure)

    E1 = kin_sfxn_network.whole_pose_scoring_module(kin_sfxn_network.full_coords).sum()
    assert E1 < E0


@pytest.mark.parametrize("n_poses", [1, 3, 10, 30])
@pytest.mark.benchmark(group=["minimize_pose_stack"])
def test_minimize_w_pose_and_sfxn_benchmark(
    benchmark, ubq_pdb, default_database, torch_device, n_poses
):
    if torch_device == torch.device("cpu"):
        return

    pose_stack1 = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose_stack = PoseStackBuilder.from_poses(
        [pose_stack1] * n_poses, device=torch_device
    )
    start_coords = pose_stack.coords.clone()

    sfxn = ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(ScoreType.fa_ljatr, 1.0)
    sfxn.set_weight(ScoreType.fa_ljrep, 0.55)
    sfxn.set_weight(ScoreType.fa_lk, 0.8)

    @benchmark
    def run():
        pose_stack.coords[:] = start_coords

        cart_sfxn_network = CartesianSfxnNetwork(sfxn, pose_stack)
        optimizer = LBFGS_Armijo(cart_sfxn_network.parameters(), lr=0.1, max_iter=20)

        cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)

        def closure():
            optimizer.zero_grad()
            E = cart_sfxn_network().sum()
            E.backward()
            return E

        optimizer.step(closure)

        cart_sfxn_network.whole_pose_scoring_module(cart_sfxn_network.full_coords)

    run


def test_minimizer(ubq_pdb, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = beta2016_score_function(device=torch_device)

    wpsm = sfxn.render_whole_pose_scoring_module(pose_stack)
    wpsm(pose_stack.coords)

    network = CartesianSfxnNetwork(sfxn, pose_stack)
    optimizer = LBFGS_Armijo(network.parameters(), lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        E = network().sum()
        E.backward()
        return E

    Estart = network().sum()
    optimizer.step(closure)
    Estop = network().sum()
    assert Estop < Estart


def test_extra_term_minimization_cuda_graph_matches_eager(disulfide_pdb, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph test")

    from tmol.optimization._minimizers import (
        CartesianMinimizer,
        KinematicMinimizer,
        run_cart_min,
        run_kin_min,
    )

    pose_stack = pose_stack_from_file(
        disulfide_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = beta2016_score_function(device=torch_device)
    ff = FoldForest.reasonable_fold_forest(pose_stack)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_named_torsions = True
    mm.move_all_jumps = True

    cart_net = CartesianSfxnNetwork(sfxn, pose_stack, cuda_graph=True)
    kin_net = _build_kinforest_network(pose_stack, sfxn, ff, mm, cuda_graph=True)
    assert cart_net._use_outer_graph
    assert kin_net._use_direct_plan_cuda_graph
    assert cart_net._graph_scoring is not None
    assert kin_net._graph_scoring is not None
    assert len(list(cart_net.parameters())) == 1
    assert len(list(kin_net.parameters())) == 1

    out_cart_cg = run_cart_min(
        pose_stack, sfxn, optimizer_kwargs={"max_iter": 25}, cuda_graph=True
    )
    out_cart_eg = run_cart_min(
        pose_stack, sfxn, optimizer_kwargs={"max_iter": 25}, cuda_graph=False
    )
    torch.testing.assert_close(out_cart_cg.coords, out_cart_eg.coords, atol=0, rtol=0)

    out_kin_cg = run_kin_min(
        pose_stack, sfxn, ff, mm, optimizer_kwargs={"max_iter": 25}, cuda_graph=True
    )
    out_kin_eg = run_kin_min(
        pose_stack, sfxn, ff, mm, optimizer_kwargs={"max_iter": 25}, cuda_graph=False
    )
    torch.testing.assert_close(out_kin_cg.coords, out_kin_eg.coords, atol=0, rtol=0)

    cmin = CartesianMinimizer(cuda_graph=True)
    kmin = KinematicMinimizer(cuda_graph=True)
    for rep_w in (0.2, 0.8):
        sfxn.set_weight(ScoreType.fa_ljrep, rep_w)
        torch.testing.assert_close(
            cmin(pose_stack, sfxn, optimizer_kwargs={"max_iter": 20}).coords,
            run_cart_min(
                pose_stack, sfxn, optimizer_kwargs={"max_iter": 20}, cuda_graph=False
            ).coords,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            kmin(pose_stack, sfxn, ff, mm, optimizer_kwargs={"max_iter": 20}).coords,
            run_kin_min(
                pose_stack,
                sfxn,
                ff,
                mm,
                optimizer_kwargs={"max_iter": 20},
                cuda_graph=False,
            ).coords,
            atol=0,
            rtol=0,
        )
