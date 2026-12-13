import copy

import pytest
import torch

from tmol import (
    EnergyTensorPlan,
    ScoreFunction,
    beta2016_score_function,
    pack_rotamers,
    pose_stack_from_file,
    tensor_runtime_id,
)
from tmol.io.details._build_missing_leaf_atoms import _build_missing_leaf_atoms
from tmol.pack import PreparedOptHTask
from tmol.score._tensor_scoring import ScoringTensorParameters
from tmol.tests.pack.test_tensor_opth_conformers import _orientation_score


@pytest.mark.parametrize("fixture", ["ubq_pdb", "rna_pdb"])
def test_energy_plan_roundtrip_live_geometry_and_gradients(
    request, fixture, torch_device, tmp_path, monkeypatch
):
    pose = pose_stack_from_file(
        request.getfixturevalue(fixture),
        residue_end=18,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pbt = pose.packed_block_types
    types = pose.block_type_ind64
    atom = torch.arange(pbt.max_n_atoms, device=pose.device)
    real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types][..., None])
    missing = pbt.atom_is_hydrogen[types].bool() & real
    hydrogen = torch.where(missing[real])[0]
    source = torch.where(~missing[real])[0].flip(0)
    scorer = beta2016_score_function(
        device=torch_device
    ).render_whole_pose_scoring_module(pose)
    orientation = _orientation_score(torch_device)
    params = ScoringTensorParameters("energy-plan-test")
    plan = EnergyTensorPlan.from_pose(pose, source, scorer, orientation, params)
    assert plan.to(torch_device)._state["schema"] == "tmol.energy-tensors.v1"
    spec = plan.save(tmp_path / "topology.bin")
    params.save(tmp_path / "parameters.pt")
    params = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "energy-plan-test", device=torch_device
    )
    with pytest.raises(ValueError, match="runtime"):
        EnergyTensorPlan.load(tmp_path, spec, "different")
    bound = EnergyTensorPlan.load(
        tmp_path, spec, params.runtime_id, device=torch_device
    ).bind(params)
    other_head = bound.fork()
    assert other_head.scorer is not bound.scorer
    task = PreparedOptHTask(pose, flip_NHQ=False)
    for displacement in (0.0, 0.031):
        heavy = pose.coords[0, source]
        heavy = heavy + displacement * heavy.sin()
        packed = torch.full_like(pose.coords, float("nan"))
        packed[0, source] = heavy
        block = packed.new_zeros((*real.shape, 3))
        block[real] = packed[pose.real_atoms]
        fresh = _build_missing_leaf_atoms(
            pbt, types, real, block, missing, pose.inter_residue_connections
        )[0]
        changed = copy.copy(pose)
        changed.coords = fresh
        selected = pack_rotamers(
            changed, orientation, task, seed=73, anneal_device=torch_device
        )
        expected = fresh.clone()
        expected[0, hydrogen] = selected.coords[0, hydrogen]
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state(torch_device)
            if torch_device.type == "cuda"
            else None
        )
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                raise AssertionError("Online preparation or artifact I/O is forbidden")

            patch.setattr(ScoreFunction, "render_whole_pose_scoring_module", forbidden)
            patch.setattr(ScoreFunction, "render_rotamer_scoring_module", forbidden)
            patch.setattr(torch, "load", forbidden)
            actual_fresh = bound.complete(heavy)
            actual = bound.optimize_hydrogens(actual_fresh, seed=73)
            torch.testing.assert_close(actual_fresh, fresh, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(actual[0, source], heavy, rtol=0, atol=0)
            assert torch.equal(torch.random.get_rng_state(), cpu_rng)
            if cuda_rng is not None:
                assert torch.equal(torch.cuda.get_rng_state(torch_device), cuda_rng)
            live = actual.double().requires_grad_()
            want = scorer(live)
            got = bound.scorer(live)
            # A second head must not overwrite saved native derivatives.
            other_live = (actual + 0.01 * actual.sin()).double().requires_grad_()
            other = other_head.scorer(other_live)
            torch.autograd.grad(other.sum(), other_live)
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
            torch.testing.assert_close(
                torch.autograd.grad(got.sum(), live)[0],
                torch.autograd.grad(want.sum(), live)[0],
                rtol=1e-5,
                atol=1e-8,
            )
    with pytest.raises(ValueError, match="layout"):
        bound.complete(heavy[:-1])
    with pytest.raises(ValueError, match="layout"):
        bound.optimize_hydrogens(actual.double(), seed=73)


def test_energy_plan_shares_canonical_residue_tables_and_stages_async(
    ubq_pdb, rna_pdb, torch_device, tmp_path
):
    pose_a = pose_stack_from_file(
        ubq_pdb,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    pose_b = pose_stack_from_file(
        ubq_pdb,
        residue_start=11,
        residue_end=22,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    orientation = _orientation_score(torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    params = ScoringTensorParameters("shared-canonical-runtime")

    specs = []
    for i, pose in enumerate((pose_a, pose_b)):
        pbt = pose.packed_block_types
        types = pose.block_type_ind64
        atom = torch.arange(pbt.max_n_atoms, device=pose.device)
        real = (types >= 0)[..., None] & (atom < pbt.n_atoms[types][..., None])
        missing = pbt.atom_is_hydrogen[types].bool() & real
        source = torch.where(~missing[real])[0]
        scorer = sfxn.render_whole_pose_scoring_module(pose)
        plan = EnergyTensorPlan.from_pose(pose, source, scorer, orientation, params)
        spec = plan.save(tmp_path / f"pose_{i}.bin")
        # Canonical residue tables live in params, keeping per-record plans compact.
        assert spec["decoded_bytes"] < 1_000_000
        specs.append((pose, source, scorer, spec))
        if i == 0:
            params_after_first = params.nbytes
        else:
            assert params.nbytes == params_after_first

    params.save(tmp_path / "parameters.pt")
    loaded_params = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "shared-canonical-runtime", device=torch_device
    )
    pin = torch_device.type == "cuda"
    for pose, source, scorer, spec in specs:
        parsed = EnergyTensorPlan._load_host(
            tmp_path, spec, loaded_params.runtime_id, pin_memory=pin
        )
        staged = EnergyTensorPlan._from_host(
            parsed,
            loaded_params.runtime_id,
            device=torch_device,
            non_blocking=pin,
        ).bind(loaded_params)
        if pin:
            torch.cuda.synchronize(torch_device)
        heavy = pose.coords[0, source]
        completed = staged.complete(heavy)
        packed = staged.optimize_hydrogens(completed, seed=43)
        live = packed.double().requires_grad_()
        want = scorer(live)
        got = staged.scorer(live)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)


def test_general_user_one_line_from_pose_and_differentiable_score(
    ubq_pdb, torch_device, tmp_path
):
    pose = pose_stack_from_file(
        ubq_pdb,
        residue_end=12,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    rid = tensor_runtime_id()
    assert len(rid) == 64 and rid == tensor_runtime_id()

    params = ScoringTensorParameters(rid)
    plan = EnergyTensorPlan.from_pose(pose, parameters=params)
    spec = plan.save(tmp_path / "ubq.bin")
    params.save(tmp_path / "parameters.pt")

    loaded_params = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", rid, device=torch_device
    )
    pin = torch_device.type == "cuda"
    parsed = EnergyTensorPlan.load_host(tmp_path, spec, rid, pin_memory=pin)
    bound = EnergyTensorPlan.from_host(
        parsed, rid, non_blocking=pin, device=torch_device
    ).bind(loaded_params)
    if pin:
        torch.cuda.synchronize(torch_device)

    source = bound.source_heavy_to_packed
    heavy = (
        (pose.coords[0, source] + 0.02 * pose.coords[0, source].sin())
        .detach()
        .requires_grad_()
    )
    energy = bound.score(heavy, seed=73)
    grad = torch.autograd.grad(energy.sum(), heavy)[0]

    # Compare against explicit complete -> optimize_hydrogens -> float64 scorer
    with torch.no_grad():
        completed = bound.complete(heavy.detach())
        oriented = bound.optimize_hydrogens(completed, seed=73)
    ref_heavy = heavy.detach().clone().requires_grad_()
    pose_idx = torch.zeros_like(source)
    ref_live = oriented.double().index_put((pose_idx, source), ref_heavy.double())
    ref_energy = bound.fork().scorer(ref_live)
    ref_grad = torch.autograd.grad(ref_energy.sum(), ref_heavy)[0]

    torch.testing.assert_close(energy, ref_energy, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-8)
