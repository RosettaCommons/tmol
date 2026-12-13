"""Round-trip prepared tensor scoring without chemical/native object pickles."""

import pytest
import torch

from tmol import ScoreFunction, beta2016_score_function, pose_stack_from_file
from tmol.score._tensor_scoring import ScoringTensorParameters, TensorScoringPlan


@pytest.fixture
def tensor_score_pose(ubq_pdb, torch_device):
    return pose_stack_from_file(
        ubq_pdb,
        residue_end=8,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        device=torch_device,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensor_score_roundtrip(tensor_score_pose, tmp_path, dtype, monkeypatch):
    pose = tensor_score_pose
    scorer = beta2016_score_function(
        device=pose.device
    ).render_whole_pose_scoring_module(pose)
    parameters = ScoringTensorParameters("test-runtime")
    plan = TensorScoringPlan.from_scorer(scorer, tuple(pose.coords.shape), parameters)
    table_bytes = parameters.nbytes
    # Equal tables from another export must not increase shared storage.
    TensorScoringPlan.from_scorer(scorer, tuple(pose.coords.shape), parameters)
    assert parameters.nbytes == table_bytes
    assert table_bytes > 0
    parameters.save(tmp_path / "parameters.pt")
    plan.save(tmp_path / "record.pt")
    loaded = ScoringTensorParameters.load(
        tmp_path / "parameters.pt", "test-runtime", device=pose.device
    )
    restored = TensorScoringPlan.load(tmp_path / "record.pt", "test-runtime")

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering is forbidden after preparation")

    monkeypatch.setattr(ScoreFunction, "render_whole_pose_scoring_module", forbidden)
    first = restored.bind(loaded, dtype=dtype)
    heads = [first, first.fork(), first.fork()]
    # Independent heads keep all outputs alive until a combined backward, and
    # each pass uses new geometry to catch captured reference coordinates.
    for offset in (0.0, 0.017):
        coordinates = [
            (
                pose.coords.to(dtype)
                + (offset + i * 0.003) * torch.sin(pose.coords.to(dtype))
            )
            .detach()
            .requires_grad_()
            for i in range(len(heads))
        ]
        expected_coords = [x.detach().clone().requires_grad_() for x in coordinates]
        expected = [
            scorer(x, sum_terms=False, apply_weights=False) for x in expected_coords
        ]
        actual = [
            head(x, sum_terms=False, apply_weights=False)
            for head, x in zip(heads, coordinates)
        ]
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, rtol=1e-5, atol=1e-8)
        gradients = torch.autograd.grad(sum(v.sum() for v in actual), coordinates)
        expected_gradients = torch.autograd.grad(
            sum(v.sum() for v in expected), expected_coords
        )
        grad_atol = (
            5e-8 if (dtype == torch.float32 and pose.device.type == "cuda") else 1e-8
        )
        for gradient, expected_gradient in zip(gradients, expected_gradients):
            torch.testing.assert_close(
                gradient, expected_gradient, rtol=1e-5, atol=grad_atol
            )
        x = coordinates[0].detach().requires_grad_()
        y = expected_coords[0].detach().requires_grad_()
        actual_weighted = heads[0](x)
        expected_weighted = scorer(y)
        torch.testing.assert_close(
            actual_weighted, expected_weighted, rtol=1e-5, atol=1e-8
        )
        torch.testing.assert_close(
            torch.autograd.grad(actual_weighted.sum(), x)[0],
            torch.autograd.grad(expected_weighted.sum(), y)[0],
            rtol=1e-5,
            atol=1e-8,
        )


def test_tensor_score_rejects_wrong_runtime_and_corruption(tensor_score_pose, tmp_path):
    pose = tensor_score_pose
    scorer = beta2016_score_function(
        device=pose.device
    ).render_whole_pose_scoring_module(pose)
    parameters = ScoringTensorParameters("qualified-runtime")
    plan = TensorScoringPlan.from_scorer(scorer, tuple(pose.coords.shape), parameters)
    path = tmp_path / "record.pt"
    plan.save(path)
    with pytest.raises(ValueError, match="runtime"):
        TensorScoringPlan.load(path, "another-runtime")
    state = torch.load(path, weights_only=True)
    key = next(k for k, t in state["tensors"].items() if t.numel() > 0)
    state["tensors"][key].reshape(-1)[0] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="Corrupt"):
        TensorScoringPlan.load(path, "qualified-runtime")
    bound = plan.bind(parameters, dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        bound(pose.coords[:, :-1])
    with pytest.raises(ValueError, match="dtype"):
        bound(pose.coords.to(device="cpu", dtype=torch.float16))


def test_tensor_score_rejects_custom_kernel(tensor_score_pose):
    pose = tensor_score_pose
    scorer = beta2016_score_function(
        device=pose.device
    ).render_whole_pose_scoring_module(pose)
    term = next(t for t in scorer.term_modules if hasattr(t, "term_score_poses"))
    original = term.term_score_poses
    term.term_score_poses = lambda *args: original(*args)
    with pytest.raises(ValueError, match="Unsupported"):
        TensorScoringPlan.from_scorer(
            scorer,
            tuple(pose.coords.shape),
            ScoringTensorParameters("test-runtime"),
        )


def test_shared_bundle_disjoint_chemistries(
    dna_pdb, torch_device, tmp_path, monkeypatch
):
    from tmol import ParameterDatabase, pose_stack_from_atom_array
    from tmol.tests.data import data_path
    from tmol.tests.ligand.test_protein_ligand_ddg import (
        PLI_DATA_DIR,
        _load_complex_cif,
    )

    parameters = ScoringTensorParameters("mixed-chemistry-runtime")
    expected = []
    for name in ("dna", "disulfide", "ligand", "metal"):
        if name == "ligand":
            pose, context = pose_stack_from_atom_array(
                _load_complex_cif("cdk2"),
                ligand_params_files=[str(PLI_DATA_DIR / "cdk2.xtal-lig.mmff94.tmol")],
                prepare_ligands=True,
                optimize_hydrogens=False,
                return_context=True,
                device=torch_device,
            )
        else:
            path = {
                "dna": dna_pdb,
                "disulfide": data_path("disulfide/6dmz_3_47_ld.cif"),
                # Keep metal-kernel coverage independent of ligand preparation:
                # the zinc fixture also contains unprepared glycerol.
                "metal": data_path("metal_fixtures/fe_rubredoxin_30oh.cif.zst"),
            }[name]
            pose, context = pose_stack_from_file(
                path,
                optimize_hydrogens=False,
                prepare_ligands=True,
                return_context=True,
                missing_density_distance_threshold=0.0,
                device=torch_device,
            )
        scorer = beta2016_score_function(
            param_db=context.parameter_database,
            device=torch_device,
        ).render_whole_pose_scoring_module(pose)
        plan = TensorScoringPlan.from_scorer(
            scorer, tuple(pose.coords.shape), parameters
        )
        plan.save(tmp_path / f"{name}.pt")
        rows = []
        for offset in (0.0, 0.013):
            coords = (
                (pose.coords.double() + offset * torch.sin(pose.coords.double()))
                .detach()
                .requires_grad_()
            )
            energies = scorer(coords, sum_terms=False, apply_weights=False)
            (gradient,) = torch.autograd.grad(energies.sum(), coords)
            assert torch.isfinite(energies).all()
            assert torch.isfinite(gradient).all()
            rows.append(
                (coords.detach().cpu(), energies.detach().cpu(), gradient.cpu())
            )
        expected.append((name, rows))
    parameters.save(tmp_path / "parameters.pt")
    parameters = ScoringTensorParameters.load(
        tmp_path / "parameters.pt",
        "mixed-chemistry-runtime",
        device=torch_device,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Online chemistry or scorer rendering is forbidden")

    monkeypatch.setattr(ScoreFunction, "render_whole_pose_scoring_module", forbidden)
    monkeypatch.setattr(ScoreFunction, "pre_work_initialization", forbidden)
    monkeypatch.setattr(ParameterDatabase, "get_default", forbidden)
    for name, rows in expected:
        # No bound scorer from the previous topology is reused.
        plan = TensorScoringPlan.load(
            tmp_path / f"{name}.pt", "mixed-chemistry-runtime"
        )
        scorer = plan.bind(parameters, dtype=torch.float64)
        for coordinates, energies, expected_gradient in rows:
            coordinates = coordinates.to(torch_device).requires_grad_()
            with monkeypatch.context() as patch:
                patch.setattr(torch, "load", forbidden)
                actual = scorer(coordinates, sum_terms=False, apply_weights=False)
                (gradient,) = torch.autograd.grad(actual.sum(), coordinates)
            torch.testing.assert_close(actual.cpu(), energies, rtol=1e-5, atol=1e-8)
            torch.testing.assert_close(
                gradient.cpu(), expected_gradient, rtol=1e-5, atol=1e-8
            )
