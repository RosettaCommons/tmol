import os
import subprocess
import sys

import torch
import pytest
import attrs

from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
from tmol.optimization._minimizers import (
    CartesianMinimizer,
    _build_kinforest_network,
    KinematicMinimizer,
    _ReusableLBFGSFactory,
    _run_min,
)
from tmol import (
    PoseStack,
    run_kin_min,
    beta2016_score_function,
    FoldForest,
    MoveMap,
)


@pytest.mark.parametrize("per_pose", [False, True])
def test_run_min_value_only_matches_standard(per_pose):
    class QuadraticNetwork(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Parameter(torch.tensor([8.0, -3.0], dtype=torch.float64))
            self.segment_ids = torch.arange(2, dtype=torch.int64)
            self.grad_modes = []

        def forward(self):
            self.grad_modes.append(torch.is_grad_enabled())
            return (self.x - self.x.new_tensor([1.0, 2.0])) ** 2

        def pose_stack_from_dofs(self):
            return self.x.detach().clone()

    results = []
    for value_only in (False, True):
        network = QuadraticNetwork()
        result = _run_min(
            network,
            optimizer_kwargs={
                "value_only_line_search": value_only,
                "max_iter": 6,
                "rtol": 1.0e-8,
                "atol": 1.0e-8,
                "gradtol": 1.0e-12,
                "history_size": 4,
            },
            per_pose=per_pose,
        )
        assert (False in network.grad_modes) == value_only
        torch.testing.assert_close(
            network.x.grad, 2 * (result - result.new_tensor([1.0, 2.0]))
        )
        results.append((result, network.x.grad.detach().clone()))
    for standard, value_only in zip(*results):
        torch.testing.assert_close(value_only, standard, rtol=0.0, atol=0.0)


def test_build_kinforest_sfxn_network_smoke(
    jagged_stack_of_465_res_ubqs: PoseStack,
    ff_3_jagged_ubq_465res_H: torch.Tensor,
    torch_device,
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff = FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
    sfxn = beta2016_score_function(device=torch_device)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True

    kf_sfxn_net = _build_kinforest_network(pose_stack, sfxn, ff, mm)
    # Reset a jagged network with different fixed DOFs and padding. Direct
    # evaluation must use the new base in every slot it does not overwrite.
    coords = pose_stack.coords * 1.01
    coords[~pose_stack.real_atoms] = 123.0
    updated = attrs.evolve(pose_stack, coords=coords)
    assert kf_sfxn_net._reset(sfxn, updated, ff, mm)
    assert kf_sfxn_net.direct_value_and_grad() is not None
    torch.testing.assert_close(kf_sfxn_net._work_dofs, kf_sfxn_net.full_dofs)
    torch.testing.assert_close(kf_sfxn_net._work_coords, kf_sfxn_net.full_coords)

    # Updating raw DOFs (including fixed slots) must refresh _work_dofs so
    # direct evaluation matches autograd evaluation.
    shifted_dofs = kf_sfxn_net.full_dofs.clone()
    fixed_mask = ~kf_sfxn_net.dof_mask
    shifted_dofs[fixed_mask] = shifted_dofs[fixed_mask] + 1e-3
    kf_sfxn_net._set_initial_dofs(shifted_dofs)
    direct_energy = kf_sfxn_net.direct_value_and_grad()
    assert direct_energy is not None
    direct_grad = kf_sfxn_net.masked_dofs.grad.detach().clone()
    kf_sfxn_net.masked_dofs.grad = None
    ref_energy = kf_sfxn_net()
    ref_energy.sum().backward()
    torch.testing.assert_close(direct_energy, ref_energy.detach())
    torch.testing.assert_close(direct_grad, kf_sfxn_net.masked_dofs.grad.detach())
    torch.testing.assert_close(kf_sfxn_net._work_dofs, kf_sfxn_net.full_dofs)


def test_cartesian_minimizer_reuses_compatible_network(
    jagged_stack_of_465_res_ubqs: PoseStack,
    torch_device,
):
    # Isolate state reuse from float32 CUDA accumulation-order roundoff.
    pose_stack = attrs.evolve(
        jagged_stack_of_465_res_ubqs,
        coords=jagged_stack_of_465_res_ubqs.coords.double(),
    )
    sfxn = beta2016_score_function(device=torch_device)
    minimizer = CartesianMinimizer(cuda_graph=torch_device.type == "cuda")
    kwargs = {"max_iter": 3, "gradtol": 0.0, "atol": 0.0, "rtol": 0.0}

    first = minimizer(pose_stack, sfxn, optimizer_kwargs=kwargs)
    network = minimizer.network
    optimizer = minimizer.optimizer
    assert network is not None
    assert optimizer is not None
    second_input = attrs.evolve(pose_stack, coords=pose_stack.coords.clone())
    second = minimizer(second_input, sfxn, optimizer_kwargs=kwargs)

    assert minimizer.network is network
    assert minimizer.optimizer is optimizer
    assert minimizer.last_optimizer_reused
    torch.testing.assert_close(second.coords, first.coords)


def test_run_kin_min_torch_lbfgs(
    jagged_stack_of_465_res_ubqs: PoseStack,
    ff_3_jagged_ubq_465res_H: torch.Tensor,
    torch_device,
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff = FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
    sfxn = beta2016_score_function(device=torch_device)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True

    wpsm = sfxn.render_whole_pose_scoring_module(pose_stack)

    start_score = wpsm(pose_stack.coords)
    minimized_pose_stack = run_kin_min(
        pose_stack,
        sfxn,
        ff,
        mm,
        optimizer_cls=torch.optim.LBFGS,
        optimizer_kwargs={"lr": 1, "max_iter": 200, "line_search_fn": "strong_wolfe"},
    )
    end_score = wpsm(minimized_pose_stack.coords)

    assert torch.all(end_score < start_score)


def test_kinematic_minimizer_reuses_compatible_network(
    jagged_stack_of_465_res_ubqs: PoseStack,
    ff_3_jagged_ubq_465res_H: torch.Tensor,
    torch_device,
):
    pose_stack = jagged_stack_of_465_res_ubqs
    ff = FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
    sfxn = beta2016_score_function(device=torch_device)
    mm = MoveMap.from_pose_stack(pose_stack)
    mm.move_all_jumps = True
    mm.move_all_named_torsions = True
    minimizer = KinematicMinimizer(cuda_graph=torch_device.type == "cuda")
    kwargs = {"max_iter": 3, "gradtol": 0.0, "atol": 0.0, "rtol": 0.0}

    first = minimizer(pose_stack, sfxn, ff, mm, optimizer_kwargs=kwargs)
    network = minimizer.network
    optimizer = minimizer.optimizer
    assert network is not None
    assert optimizer is not None
    second_input = attrs.evolve(pose_stack, coords=pose_stack.coords.clone())
    second = minimizer(second_input, sfxn, ff, mm, optimizer_kwargs=kwargs)

    assert minimizer.network is network
    assert minimizer.optimizer is optimizer
    assert minimizer.last_optimizer_reused
    torch.testing.assert_close(second.coords, first.coords, atol=1e-4, rtol=1e-4)


class _SegmentedRosenbrock(torch.nn.Module):
    """Three independent 2-D Rosenbrock segments with per-segment energies."""

    def __init__(self, device, segment_ids=None):
        super().__init__()
        start = torch.tensor([-1.2, 1.0, 0.5, -0.4, 2.0, 2.5], dtype=torch.float64)
        self.x = torch.nn.Parameter(start.to(device))
        self.segment_ids = (
            torch.arange(3, device=device).repeat_interleave(2)
            if segment_ids is None
            else segment_ids
        )

    def forward(self):
        a, b = self.x[0::2], self.x[1::2]
        return (1 - a) ** 2 + 100 * (b - a * a) ** 2

    def pose_stack_from_dofs(self):
        return self.x.detach().clone()


_BASE = {"max_iter": 20, "history_size": 3, "rtol": 0.0, "atol": 0.0, "gradtol": 0.0}


@pytest.mark.parametrize(
    "stages",
    [
        pytest.param([{"max_iter": 12}, {"max_iter": 30}], id="max_iter"),
        pytest.param([{"lr": 0.5}, {"lr": 1.0}], id="lr"),
        pytest.param(
            [{"rtol": 1e-3, "atol": 1e-2}, {"gradtol": 1e-1, "patience": 1}],
            id="tolerances",
        ),
        pytest.param(
            [{"history_size": 5}, {"history_size": 200, "max_iter": 4}],
            id="history_capacity",
        ),
        pytest.param(
            [{"minstep": 1e-3, "fixed_iterations": True}, {}], id="minstep_fixed"
        ),
        pytest.param([{"value_only_line_search": True}, {}], id="value_only"),
    ],
)
def test_reused_lbfgs_matches_fresh_after_scalar_changes(stages, torch_device):
    """Changing scalar options reuses the optimizer and keeps fresh trajectories."""
    factory = _ReusableLBFGSFactory()
    reused = _SegmentedRosenbrock(torch_device)
    start = reused.x.detach().clone()
    for stage, change in enumerate([{}, *stages, {}]):
        kwargs = {**_BASE, **change}
        with torch.no_grad():
            reused.x.copy_(start)
        actual = _run_min(reused, optimizer_cls=factory, optimizer_kwargs=kwargs)
        assert factory.last_reused == (stage > 0)
        fresh, fresh_factory = (
            _SegmentedRosenbrock(torch_device),
            _ReusableLBFGSFactory(),
        )
        expected = _run_min(fresh, optimizer_cls=fresh_factory, optimizer_kwargs=kwargs)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(reused.x.grad, fresh.x.grad, rtol=0.0, atol=0.0)
        actual_state = factory.optimizer.state[reused.x]
        expected_state = fresh_factory.optimizer.state[fresh.x]
        for name in ("n_iter", "func_evals", "history_count", "history_start"):
            assert actual_state[name] == expected_state[name], name
        assert (
            actual_state["old_dirs_mat"].shape == expected_state["old_dirs_mat"].shape
        )


@pytest.mark.parametrize(
    "change, reused",
    [
        ({"n_segments": 3}, False),
        ({"segment_ids": "new"}, False),
        ({"patience": 3}, True),
    ],
)
def test_reused_lbfgs_rebuilds_for_segment_layout(change, reused, torch_device):
    factory = _ReusableLBFGSFactory()
    network = _SegmentedRosenbrock(torch_device)
    _run_min(network, optimizer_cls=factory, optimizer_kwargs=_BASE)
    first = factory.optimizer
    change = dict(change)
    if change.pop("segment_ids", None) == "new":
        network.segment_ids = network.segment_ids.clone()
    if "n_segments" in change:
        network.n_segments = change.pop("n_segments")
    _run_min(network, optimizer_cls=factory, optimizer_kwargs={**_BASE, **change})
    assert factory.last_reused == reused
    assert (factory.optimizer is first) == reused


def test_reused_lbfgs_rejects_invalid_settings_like_fresh(torch_device):
    factory = _ReusableLBFGSFactory()
    network = _SegmentedRosenbrock(torch_device)
    _run_min(network, optimizer_cls=factory, optimizer_kwargs=_BASE)
    layout = {**_BASE, "segment_ids": network.segment_ids}
    for bad in (
        {"patience": 0},
        {"patience": True},
        {"history_size": 0},
        {"history_size": -1},
        {"max_iter": -1},
        {"max_iter": False},
        {"lr": 0.0},
        {"lr": -1.0},
        {"lr": float("nan")},
        {"rtol": -1.0},
        {"minstep": -1.0},
        {"minstep": float("nan")},
    ):
        with pytest.raises(ValueError, match="must be"):
            LBFGS_Armijo([network.x], **{**layout, **bad})
        with pytest.raises(ValueError, match="must be"):
            factory([network.x], **{**layout, **bad})
        assert factory.optimizer.param_groups[0]["patience"] == 5
        assert factory.optimizer.param_groups[0]["rtol"] == 0.0
    with pytest.raises(TypeError):
        factory([network.x], **layout, unknown_option=1)


def test_run_kin_min_inherits_pose_coord_dtype(
    jagged_stack_of_465_res_ubqs: PoseStack,
    ff_3_jagged_ubq_465res_H,
    torch_device,
):
    from tmol import run_kin_min
    from tmol.optimization._minimizers import KinematicMinimizer

    pose64 = attrs.evolve(
        jagged_stack_of_465_res_ubqs,
        coords=jagged_stack_of_465_res_ubqs.coords.double(),
    )
    ff = FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
    sfxn = beta2016_score_function(device=torch_device)
    mm = MoveMap.from_pose_stack(pose64)
    mm.move_all_named_torsions = True

    out = run_kin_min(pose64, sfxn, ff, mm, optimizer_kwargs={"max_iter": 3})
    assert out.coords.dtype == torch.float64
    assert torch.isfinite(out.coords).all()

    minimizer = KinematicMinimizer(cuda_graph=torch_device.type == "cuda")
    out2 = minimizer(pose64, sfxn, ff, mm, optimizer_kwargs={"max_iter": 3})
    assert minimizer.network.kin_dtype == torch.float64
    assert out2.coords.dtype == torch.float64
    assert torch.isfinite(out2.coords).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_zero_dof_minimization_skips_cuda_graph_capture(ubq_pdb):
    from tmol import pose_stack_from_file, run_cart_min, run_kin_min

    device = torch.device("cuda")
    pose = pose_stack_from_file(ubq_pdb, device=device, residue_end=15)
    sfxn = beta2016_score_function(device=device)
    ff = FoldForest.reasonable_fold_forest(pose)
    empty_mm = MoveMap.from_pose_stack(pose)
    empty_mask = torch.zeros_like(pose.real_atoms)

    captures = 0
    orig_begin = torch.cuda.CUDAGraph.capture_begin

    def counted_begin(self, *args, **kwargs):
        nonlocal captures
        captures += 1
        return orig_begin(self, *args, **kwargs)

    torch.cuda.CUDAGraph.capture_begin = counted_begin
    try:
        kin_out = run_kin_min(pose, sfxn, ff, empty_mm, cuda_graph=True)
        cart_out = run_cart_min(pose, sfxn, coord_mask=empty_mask, cuda_graph=True)
    finally:
        torch.cuda.CUDAGraph.capture_begin = orig_begin

    assert captures == 0
    torch.testing.assert_close(kin_out.coords, pose.coords, atol=0, rtol=0)
    torch.testing.assert_close(cart_out.coords, pose.coords, atol=0, rtol=0)


def test_cpu_minimization_without_cuda_devices(ubq_pdb):
    code = (
        "import sys, torch\n"
        "from tmol import (\n"
        "    FoldForest, MoveMap, beta2016_score_function,\n"
        "    pose_stack_from_file, run_cart_min, run_kin_min,\n"
        ")\n"
        "assert not torch.cuda.is_available()\n"
        "device = torch.device('cpu')\n"
        "pose = pose_stack_from_file(sys.argv[1], device=device, residue_end=15)\n"
        "sfxn = beta2016_score_function(device=device)\n"
        "ff = FoldForest.reasonable_fold_forest(pose)\n"
        "mm = MoveMap.from_pose_stack(pose)\n"
        "mm.move_all_named_torsions = True\n"
        "kin_out = run_kin_min(pose, sfxn, ff, mm, optimizer_kwargs={'max_iter': 2}, cuda_graph=False)\n"
        "cart_out = run_cart_min(pose, sfxn, optimizer_kwargs={'max_iter': 2}, cuda_graph=False)\n"
        "assert torch.isfinite(kin_out.coords).all()\n"
        "assert torch.isfinite(cart_out.coords).all()\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ubq_pdb)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_minimization_with_offloaded_whole_pose_scorer(ubq_pdb, monkeypatch):
    from tmol import pose_stack_from_file, run_cart_min, run_kin_min
    from tmol.score._mps_offload import OffloadedWholePoseScoringModule, OffloadPlan

    device = torch.device("cpu")
    pose = pose_stack_from_file(ubq_pdb, device=device, residue_end=15)
    pose64 = attrs.evolve(pose, coords=pose.coords.double())
    sfxn = beta2016_score_function(device=device)
    orig_render = sfxn.render_whole_pose_scoring_module

    def render_offloaded(ps, **kwargs):
        cpu = orig_render(ps, **kwargs)
        plan = OffloadPlan(
            host_indices=(),
            gpu_indices=tuple(range(len(cpu.term_modules))),
            host_lanes=torch.empty(0, dtype=torch.int64),
            gpu_lanes=torch.arange(cpu.weights.numel(), dtype=torch.int64),
        )
        return OffloadedWholePoseScoringModule(plan, cpu, None, cpu)

    monkeypatch.setattr(sfxn, "render_whole_pose_scoring_module", render_offloaded)
    ff = FoldForest.reasonable_fold_forest(pose64)
    mm = MoveMap.from_pose_stack(pose64)
    mm.move_all_named_torsions = True

    kin_out = run_kin_min(
        pose64, sfxn, ff, mm, optimizer_kwargs={"max_iter": 2}, cuda_graph=False
    )
    cart_out = run_cart_min(
        pose64, sfxn, optimizer_kwargs={"max_iter": 2}, cuda_graph=False
    )
    assert torch.isfinite(kin_out.coords).all()
    assert torch.isfinite(cart_out.coords).all()


def test_kinforest_default_dof_mask_includes_rbdel_gamma(torch_device):
    from tmol import extended_pose_stack_from_sequences
    from tmol.kinematics._kinematics import (
        JumpDOFTypes,
        NodeType,
        PoseStackKinematicsModule,
    )
    from tmol.optimization import KinForestSfxnNetwork

    pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    ff = FoldForest.reasonable_fold_forest(pose)
    km = PoseStackKinematicsModule(pose, ff)
    net = KinForestSfxnNetwork(pose, sfxn, km, dof_mask=None)
    jump_rows = net.dof_mask[km.kmd.forest.doftype == NodeType.jump]
    assert jump_rows.shape[0] > 0
    assert bool(jump_rows[:, : int(JumpDOFTypes.RBdel_gamma) + 1].all())


def test_cart_min_explicit_coord_mask_excludes_nan_padding(torch_device):
    from tmol import PoseStackBuilder, extended_pose_stack_from_sequences
    from tmol.optimization._minimizers import CartesianSfxnNetwork

    p1 = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    p2 = extended_pose_stack_from_sequences(["AG"], device=torch_device)
    pm = PoseStackBuilder.from_poses([p1, p2], device=torch_device)
    coords = pm.coords.clone()
    coords[~pm.real_atoms] = float("nan")
    pm = pm.replace(coords=coords)
    sfxn = beta2016_score_function(device=torch_device)
    mask = torch.ones(
        (pm.n_poses, pm.max_n_pose_atoms), dtype=torch.bool, device=torch_device
    )

    net = CartesianSfxnNetwork(sfxn, pm, coord_mask=mask)
    assert torch.isfinite(net.masked_coords).all()

    net_real = CartesianSfxnNetwork(sfxn, pm, coord_mask=pm.real_atoms)
    e_all = net()
    e_real = net_real()
    torch.testing.assert_close(e_all, e_real, atol=0, rtol=0)
    e_all.sum().backward()
    e_real.sum().backward()
    torch.testing.assert_close(
        net.masked_coords.grad, net_real.masked_coords.grad, atol=0, rtol=0
    )

    minimizer = CartesianMinimizer()
    out1 = minimizer(pm, sfxn, coord_mask=mask, optimizer_kwargs={"max_iter": 3})
    first_net = minimizer.network
    out2 = minimizer(pm, sfxn, coord_mask=mask, optimizer_kwargs={"max_iter": 3})
    out_real = CartesianMinimizer()(
        pm, sfxn, coord_mask=pm.real_atoms, optimizer_kwargs={"max_iter": 3}
    )
    assert minimizer.network is first_net
    assert torch.isfinite(out1.coords[out1.real_atoms]).all()
    torch.testing.assert_close(
        out1.coords[out1.real_atoms], out2.coords[out2.real_atoms], atol=0, rtol=0
    )
    torch.testing.assert_close(
        out1.coords[out1.real_atoms],
        out_real.coords[out_real.real_atoms],
        atol=0,
        rtol=0,
    )
    scorer = sfxn.render_whole_pose_scoring_module(pm)
    e_before = scorer(pm.coords).sum(dim=0)
    e_after = scorer(out1.coords).sum(dim=0)
    assert bool((e_after < e_before).all())


@pytest.mark.parametrize("per_pose", [False, True])
def test_run_min_zero_dofs_and_empty_pose_stack(per_pose, torch_device):
    from tmol import extended_pose_stack_from_sequences, run_cart_min
    from tmol.optimization._minimizers import CartesianSfxnNetwork

    pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    empty_mask = torch.zeros_like(pose.real_atoms)
    net_zero = CartesianSfxnNetwork(sfxn, pose, coord_mask=empty_mask)
    out_zero = _run_min(net_zero, per_pose=per_pose, optimizer_kwargs={"max_iter": 3})
    assert torch.equal(out_zero.coords, pose.coords)

    out_empty = run_cart_min(
        pose[0:0], sfxn, optimizer_kwargs={"max_iter": 3}, cuda_graph=False
    )
    assert out_empty.n_poses == 0


def test_reusable_minimizer_active_to_frozen_clears_optimizer(torch_device):
    from tmol import extended_pose_stack_from_sequences

    pose = extended_pose_stack_from_sequences(["ACDE"], device=torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    minimizer = CartesianMinimizer()

    minimizer(pose, sfxn, optimizer_kwargs={"max_iter": 2})
    assert minimizer.optimizer is not None

    empty_mask = torch.zeros_like(pose.real_atoms)
    out = minimizer(pose, sfxn, coord_mask=empty_mask, optimizer_kwargs={"max_iter": 2})
    assert torch.equal(out.coords, pose.coords)
    assert minimizer.optimizer is None
    assert minimizer._lbfgs_factory.optimizer is None
    assert minimizer.last_optimizer_reused is False
