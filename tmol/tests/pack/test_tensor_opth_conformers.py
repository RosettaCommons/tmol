import copy

import pytest
import torch

from tmol import (
    ParameterDatabase,
    ScoreFunction,
    ScoreType,
    beta2016_score_function,
    pack_rotamers,
    pose_stack_from_file,
)
from tmol.pack import PreparedOptHTask
from tmol.pack.rotamer._build_rotamers import build_rotamers
from tmol.pack.rotamer._tensor_opth_conformers import _OptHConformerPlan
from tmol.tests import requires_cuda


def test_tensor_opth_conformers_follow_live_coordinates(
    ubq_pdb, torch_device, monkeypatch
):
    pose = pose_stack_from_file(
        ubq_pdb,
        residue_end=18,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    plan = _OptHConformerPlan.from_pose(pose, prepared)
    for displacement in (0.0, 0.031):
        changed = copy.copy(pose)
        changed.coords = pose.coords + displacement * torch.sin(pose.coords)
        _, expected = build_rotamers(
            changed,
            prepared.bind(changed),
            pose.packed_block_types.chem_db,
            _annotation_plan=prepared,
        )
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                raise AssertionError("Cannot prepare topology during tensor OptH")

            patch.setattr(PreparedOptHTask, "bind", forbidden)
            actual = plan.build(changed.coords)
        for name in plan.rotamer_indices:
            reference, value = getattr(expected, name), getattr(actual, name)
            if torch.is_tensor(value):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
            else:
                assert value == reference
        torch.testing.assert_close(actual.coords, expected.coords, rtol=0, atol=0)


def test_tensor_opth_rejects_nhq_flips(ubq_pdb):
    pose = pose_stack_from_file(
        ubq_pdb,
        residue_end=3,
        optimize_hydrogens=False,
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="flip_NHQ=False"):
        _OptHConformerPlan.from_pose(pose, PreparedOptHTask(pose, flip_NHQ=True))


def _orientation_score(device: torch.device) -> ScoreFunction:
    score = beta2016_score_function(
        ParameterDatabase.get_default(),
        device=device,
    )
    for name in ("disulfide", "omega", "rama", "ref", "na_torsion", "na_torsion_well"):
        score.set_weight(getattr(ScoreType, name), 0)
    return score


def test_tensor_opth_roundtrip_seeded_packing(
    ubq_pdb, torch_device, tmp_path, monkeypatch
):
    from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES
    from tmol.pack._tensor_opth import _TensorOptHPlan
    from tmol.score._tensor_scoring import ScoringTensorParameters

    pose = pose_stack_from_file(
        ubq_pdb,
        residue_end=18,
        optimize_hydrogens=False,
        device=torch_device,
    )
    score = _orientation_score(torch_device)
    parameters = ScoringTensorParameters("opth-runtime")
    plan = _TensorOptHPlan.from_pose(pose, score, parameters)
    parameters.save(tmp_path / "parameters.pt")
    plan.save(tmp_path / "opth.pt")
    parameters = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "opth-runtime", device=torch_device
    )
    plan = _TensorOptHPlan.load(tmp_path / "opth.pt", runtime_id="opth-runtime").to(
        torch_device
    )
    bound = plan.bind(parameters, max_cached_entry_bytes=32 * 2**20)
    prepared = PreparedOptHTask(pose, flip_NHQ=False)
    for displacement in (0.0, 0.031):
        changed = copy.copy(pose)
        changed.coords = pose.coords + displacement * torch.sin(pose.coords)
        expected = pack_rotamers(
            changed, score, prepared, seed=73, anneal_device=torch_device
        )
        state = torch.random.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state(torch_device)
            if torch_device.type == "cuda"
            else None
        )
        with monkeypatch.context() as patch:

            def forbidden(*args, **kwargs):
                raise AssertionError("Online OptH preparation is forbidden")

            patch.setattr(ScoreFunction, "render_rotamer_scoring_module", forbidden)
            patch.setattr(torch, "load", forbidden)
            actual = bound(
                changed.coords,
                seed=73,
                n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
            )
        torch.testing.assert_close(actual, expected.coords, rtol=0, atol=0)
        assert torch.equal(torch.random.get_rng_state(), state)
        if cuda_state is not None:
            assert torch.equal(torch.cuda.get_rng_state(torch_device), cuda_state)


def test_tensor_opth_zero_molten_blocks_fast_return(torch_device, tmp_path):
    from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES
    from tmol.pack._tensor_opth import _TensorOptHPlan
    from tmol.score._tensor_scoring import ScoringTensorParameters

    atoms = [
        (1, "N", "PRO", 1, 0.000, 0.000, 0.000, "N"),
        (2, "CA", "PRO", 1, 1.466, 0.000, 0.000, "C"),
        (3, "C", "PRO", 1, 2.018, 1.420, 0.000, "C"),
        (4, "O", "PRO", 1, 1.260, 2.390, 0.000, "O"),
        (5, "CB", "PRO", 1, 1.855, -0.840, 1.220, "C"),
        (6, "CG", "PRO", 1, 0.790, -1.910, 1.270, "C"),
        (7, "CD", "PRO", 1, -0.485, -1.150, 0.920, "C"),
        (8, "N", "GLY", 2, 3.338, 1.540, 0.000, "N"),
        (9, "CA", "GLY", 2, 3.990, 2.845, 0.000, "C"),
        (10, "C", "GLY", 2, 5.505, 2.710, 0.000, "C"),
        (11, "O", "GLY", 2, 6.050, 1.605, 0.000, "O"),
        (12, "OXT", "GLY", 2, 6.150, 3.775, 0.000, "O"),
    ]
    pdb_path = tmp_path / "pro_gly.pdb"
    pdb_path.write_text(
        "\n".join(
            [
                f"ATOM  {i:5d}  {a:<3s} {r} A{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {e:>2s}"
                for i, a, r, rid, x, y, z, e in atoms
            ]
            + ["END", ""]
        )
    )
    pose = pose_stack_from_file(
        pdb_path,
        optimize_hydrogens=False,
        device=torch_device,
    )
    score = _orientation_score(torch_device)
    params = ScoringTensorParameters("pro-gly-fast")
    plan = _TensorOptHPlan.from_pose(pose, score, params).to(torch_device)
    bound = plan.bind(params.to(torch_device))
    assert not bound._has_molten_blocks
    actual = bound(
        pose.coords,
        seed=11,
        n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
    )
    torch.testing.assert_close(actual, pose.coords, rtol=0, atol=0)
    with pytest.raises(ValueError, match="layout"):
        bound(
            pose.coords.double(),
            seed=11,
            n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
        )


@requires_cuda
def test_cpu_export_matches_cuda_packing_and_backward(ubq_pdb, tmp_path):
    from tmol.pack._simulated_annealing import DEFAULT_ANNEAL_TRAJECTORIES
    from tmol.pack._tensor_opth import _TensorOptHPlan
    from tmol.score._tensor_scoring import ScoringTensorParameters, TensorScoringPlan

    cpu = torch.device("cpu")
    cuda = torch.device("cuda", torch.cuda.current_device())
    source = pose_stack_from_file(ubq_pdb, optimize_hydrogens=False, device=cpu)
    target = pose_stack_from_file(ubq_pdb, optimize_hydrogens=False, device=cuda)
    assert torch.equal(source.block_type_ind, target.block_type_ind.cpu())
    params = ScoringTensorParameters("cross-device")
    plan = _TensorOptHPlan.from_pose(source, _orientation_score(cpu), params)
    final = TensorScoringPlan.from_scorer(
        beta2016_score_function(device=cpu).render_whole_pose_scoring_module(source),
        tuple(source.coords.shape),
        params,
    )
    params.save(tmp_path / "shared.pt")
    params = ScoringTensorParameters.load(
        tmp_path / "shared.pt", "cross-device", device=cuda
    )
    bound = plan.to(cuda).bind(params, max_cached_entry_bytes=32 * 2**20)
    target.coords = target.coords + 0.029 * target.coords.sin()
    expected = pack_rotamers(
        target,
        _orientation_score(cuda),
        PreparedOptHTask(target, flip_NHQ=False),
        seed=42,
        anneal_device=cuda,
    )
    result = bound(
        target.coords, seed=42, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
    )
    torch.testing.assert_close(result, expected.coords, rtol=0, atol=0)
    live = result.double().requires_grad_()
    reference = beta2016_score_function(device=cuda).render_whole_pose_scoring_module(
        target
    )
    want = reference(live)
    got = final.bind(params, dtype=torch.float64)(live)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), live)[0],
        torch.autograd.grad(want.sum(), live)[0],
        rtol=1e-5,
        atol=1e-8,
    )
