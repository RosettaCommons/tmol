"""Reproduce the private native plan with both public molecular APIs."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tests.data import DATA, read_text
from tmol_core._native import CpuPlan
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.optimization._host import minimize_cartesian
from tmol_core.runtime import to_numpy
from tmol_core.scoring._host import prepare_score


@pytest.mark.parametrize(
    "filename",
    [
        "pdb/1ubq.pdb",
        "pdb/1bna.pdb",
        "pdb/bysize_015_res_1lu6.pdb",
        "metal_fixtures/fe_rubredoxin_30oh.cif.zst",
        "metal_fixtures/sf4_ferredoxin_1fdn.cif.zst",
    ],
)
def test_host_plan_matches_frontend(backend, api, device, host, filename):
    default_database = ParameterDatabase.get_default()
    source = DATA / filename
    pose = prepare_pose(source, default_database, host)
    front = api.pose_stack_from_file(source, device=device, optimize_hydrogens=False)
    np.testing.assert_allclose(pose.coords, to_numpy(front.coords), atol=1e-4)
    sf = api.beta2016_score_function(device=device)
    scorer = sf.render_whole_pose_scoring_module(front)
    prepared = prepare_score(pose, default_database, host, offload=False)
    with CpuPlan(host, prepared) as score:
        with pytest.raises(ValueError, match="shape"):
            score.value_and_grad(pose.coords[:, :-1])
        for delta in (0, 0.04):
            x = pose.coords.copy()
            x[0, 0, 0] += delta
            ref, grad = api.score_and_grad(scorer, backend.array(x))
            y, dy = score.value_and_grad(x)
            np.testing.assert_allclose(score(x), y, atol=0.005, rtol=1e-6)
            np.testing.assert_allclose(y, to_numpy(ref), atol=0.005, rtol=1e-6)
            np.testing.assert_allclose(dy, to_numpy(grad), atol=0.05, rtol=1e-6)
    score.close()
    with pytest.raises(RuntimeError, match="closed"):
        score.value_and_grad(pose.coords)


def test_host_reuses_only_compatible_tables(host):
    from tmol_core.scoring._host import _dunbrack, _pair_tables

    db = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", db, host)
    pbt, ids = pose.packed_block_types, pose.block_type_ind
    library = db.scoring.dunbrack
    tables = _dunbrack(host, pbt, ids, library)
    assert _dunbrack(host, pbt, ids[:, ::-1], library) is tables
    assert _dunbrack(host, pbt, ids[:, :1], library) is not tables
    assert _pair_tables(pbt, db, host) is _pair_tables(pbt, db, host)
    plan = prepare_score(pose, db, host)
    assert all(not a.flags.writeable for a in plan.inputs[2:])
    assert pose.coords.flags.writeable and ids.flags.writeable


def test_host_checks_spline_inputs(host):
    with pytest.raises(ValueError, match="rank"):
        host.spline(np.zeros(4, np.float32))
    with pytest.raises(ValueError, match="float32 or float64"):
        host.spline(np.zeros((4, 4), np.int32))


@pytest.fixture(scope="module")
def cdk2_host(host, tmp_path_factory):
    from tmol_core.ligand import inject_params_file

    data = DATA / "protein_ligand_test"
    database = inject_params_file(
        ParameterDatabase.get_default(), data / "cdk2.xtal-lig.mmff94.tmol"
    )
    source = tmp_path_factory.mktemp("host") / "cdk2.cif"
    source.write_text(read_text(data / "cdk2.tmol.nomin.cif.zst"))
    return prepare_pose(source, database, host), database


def test_host_rigid_grid_screen(host, cdk2_host, monkeypatch):
    from tmol_core.dock import ExactLigandScorer, LigandAligner
    from tmol_core.scoring.gridscore import GridScorer, build_grid, ligand_grid_inputs

    pose, database = cdk2_host
    xyz, names, charges, heavy = ligand_grid_inputs(pose, database)
    grids = build_grid(
        pose, names, database, voxel_spacing=0.5, bbox_padding=2.0, host=host
    )
    xyz = xyz.astype(np.float32)
    aligner = LigandAligner(n_candidates=128)
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    count = host.lib.tmol_plan_metal_submissions

    def run(offload):
        score = GridScorer(grids, names, charges, offload=offload)
        before = count()
        y, grad = score.value_and_grad(xyz[None])
        assert (count() > before) == (offload and host.lib.tmol_plan_metal_available())
        np.testing.assert_allclose(y, -18.26793, atol=2e-4)
        np.testing.assert_allclose(
            grad[0, 0], [-0.128173, -0.801572, 1.165617], atol=2e-4
        )
        return aligner.dock(xyz, score, heavy, n_placements=5, seed=12)

    cpu, accelerated = run(False), run(True)
    np.testing.assert_array_equal(cpu.candidate_indices, [115, 21, 6, 114, 60])
    np.testing.assert_array_equal(accelerated.candidate_indices, cpu.candidate_indices)
    np.testing.assert_allclose(accelerated.energies, cpu.energies, rtol=2e-5, atol=1e-3)

    exact = ExactLigandScorer(pose, database, n_placements=5, host=host, offload=True)
    before = count()
    ranked = accelerated.rescore(exact)
    assert (count() > before) == host.lib.tmol_plan_metal_available()
    np.testing.assert_array_equal(ranked.candidate_indices, [21, 115, 6, 114, 60])
    np.testing.assert_allclose(ranked.energies[:2], [758.617, 763.994], atol=0.005)

    score = GridScorer(grids, names, charges, dtype=np.float64)
    x = xyz[None].astype(np.float64)
    delta = np.zeros_like(x)
    delta[0, 0, 1] = 1e-5
    _, grad = score.value_and_grad(x)
    fd = (score(x + delta) - score(x - delta)) / 2e-5
    np.testing.assert_allclose(grad[0, 0, 1], fd, atol=1e-6)


def test_host_torsion_screen_matches_frontend(backend, api, device, host, cdk2_host):
    from tests.scientific.ligand.interface import load_complex
    from tmol_core import dock
    from tmol_core.scoring import gridscore

    if backend.framework == "jax":
        from tmol_jax import dock as frontend
        from tmol_jax.score import gridscore as grids
    else:
        from tmol import dock as frontend
        from tmol.score import gridscore as grids

    pose, db = cdk2_host
    tensor_pose, tensor_db = load_complex(api, "cdk2", device)
    xyz, names, charges, heavy = gridscore.ligand_grid_inputs(pose, db)
    options = dict(voxel_spacing=0.5, bbox_padding=2.0)
    grid = gridscore.build_grid(pose, names, db, host=host, **options)
    tensor_grid = grids.build_grid(
        tensor_pose, names, tensor_db, device=device, **options
    )
    score = gridscore.GridScorer(grid, names, charges, offload=False)
    tensor_score = grids.GridScorer(
        tensor_grid, names, backend.array(charges, np.float32), device=device
    )
    search = dict(n_candidates=128, score_batch_size=35)
    placement = dict(heavy_atom_indices=heavy, n_placements=5, seed=12)
    for selected in ((), ("chi2", "chi1")):
        rotate = dock.LigandTorsions(pose, names=selected)
        tensor_rotate = frontend.LigandTorsions(tensor_pose, names=selected)
        assert rotate.names == tensor_rotate.names == selected
        sample = dict(n_conformers=13 if selected else 1, seed=21)
        angles = rotate.sample_deltas(**sample)
        tensor_angles = tensor_rotate.sample_deltas(**sample)
        np.testing.assert_array_equal(to_numpy(tensor_angles), angles)
        coords = rotate(angles)
        tensor_coords = tensor_rotate(tensor_angles)
        np.testing.assert_allclose(to_numpy(tensor_coords), coords, atol=1e-5)
        if not selected:
            np.testing.assert_array_equal(coords[0], xyz)
        expected = dock.LigandAligner(**search).dock(coords, score, **placement)
        actual = frontend.LigandAligner(**search).dock(
            tensor_coords, tensor_score, **placement
        )
        np.testing.assert_array_equal(
            to_numpy(actual.candidate_indices), expected.candidate_indices
        )
        np.testing.assert_allclose(
            to_numpy(actual.energies), expected.energies, atol=0.002, rtol=2e-5
        )
        np.testing.assert_allclose(
            to_numpy(actual.coordinates), expected.coordinates, atol=2e-5
        )
        selected_angles = angles[expected.conformer_indices]
        replay = rotate(selected_angles, placement=expected)
        np.testing.assert_allclose(replay, expected.coordinates, atol=5e-6)
        _, cartesian = score.value_and_grad(replay)
        projected = rotate.project_gradients(replay, cartesian)
        assert projected.shape == selected_angles.shape

        # Compare the host projection with independent frontend AD at these poses.
        _, grad = backend.scalar_value_and_grad(
            lambda x: tensor_score(tensor_rotate(x, placement=actual)).sum(),
            tensor_angles[actual.conformer_indices],
        )
        np.testing.assert_allclose(grad, projected, atol=0.005, rtol=0.0002)
        _, tensor_cartesian = tensor_score.value_and_grad(actual.coordinates)
        np.testing.assert_allclose(
            to_numpy(
                tensor_rotate.project_gradients(actual.coordinates, tensor_cartesian)
            ),
            grad,
            atol=0.005,
            rtol=0.0002,
        )


def test_host_torsion_inputs(cdk2_host):
    from tmol_core.dock import LigandTorsions
    from tmol_core.scoring.grid import ligand_block_slice

    pose, _ = cdk2_host
    _, _, atoms = ligand_block_slice(pose, "LG1")
    rotate = LigandTorsions(pose, names="chi1")
    angles = rotate.sample_deltas(2, max_delta=0)
    np.testing.assert_array_equal(rotate(angles)[0], pose.coords[0, atoms])
    with pytest.raises(ValueError, match="duplicate ligand torsion"):
        LigandTorsions(pose, names=["chi1", "chi1"])
    with pytest.raises(ValueError, match="no torsion"):
        LigandTorsions(pose, names="missing")
    with pytest.raises(ValueError, match="shape"):
        rotate(angles[:, :0])
    with pytest.raises(ValueError, match="max_delta"):
        rotate.sample_deltas(5, max_delta=np.nan)
    with pytest.raises(ValueError, match="positive integer"):
        rotate.sample_deltas(0)


def test_host_exact_ligand_score(host, cdk2_host, monkeypatch):
    from tmol_core.dock import ExactLigandScorer
    from tmol_core.scoring.grid import ligand_block_slice

    pose, database = cdk2_host
    _, _, atoms = ligand_block_slice(pose, "LG1")
    x = pose.coords[:, atoms] + np.array(
        [[[0, 0, 0]], [[0.08, -0.05, 0.12]]], np.float32
    )
    with pytest.raises(ValueError, match="positive integer"):
        ExactLigandScorer(pose, database, host=host, n_placements=0)
    with pytest.raises(TypeError, match="offload"):
        ExactLigandScorer(pose, database, host=host, offload=1)
    # The automatic threshold counts eight moving ligands here.
    monkeypatch.setenv("TMOL_MPS_OFFLOAD", "1")
    x = np.tile(x, (4, 1, 1))
    count = host.lib.tmol_plan_metal_submissions
    before = count()
    exact = ExactLigandScorer(pose, database, host=host, n_placements=len(x))
    with pytest.raises(ValueError, match="shape"):
        exact(x[:1])
    energy, grad = exact.value_and_grad(x)
    np.testing.assert_allclose(exact(x), energy, atol=0.005)
    assert count() == before
    with CpuPlan(host, prepare_score(pose, database, host, offload=False)) as full:
        coords = pose.coords.copy()
        for i, placement in enumerate(x):
            coords[0, atoms] = placement
            expected, derivative = full.value_and_grad(coords)
            np.testing.assert_allclose(energy[i], expected[0], atol=0.005)
            np.testing.assert_allclose(grad[i], derivative[0, atoms], atol=1e-4)


def test_host_cartesian_minimization(host):
    database = ParameterDatabase.get_default()
    pose = prepare_pose(DATA / "pdb/1ubq.pdb", database, host)
    initial = pose.coords.copy()
    movable = np.zeros(initial.shape[:2], dtype=bool)
    movable[:, :20] = True
    with CpuPlan(host, prepare_score(pose, database, host)) as score:
        before, _ = score.value_and_grad(initial)
        with pytest.raises(ValueError, match="atom mask"):
            minimize_cartesian(score, initial, max_iter=5, movable=movable[0])
        res = minimize_cartesian(score, pose.coords, max_iter=5, movable=movable)
        after, grad = score.value_and_grad(res["x"])
        cases = [initial, res["x"]] * 3
        with ThreadPoolExecutor(max_workers=2) as pool:
            values = list(pool.map(score, cases))
        np.testing.assert_allclose(values, [before, after] * 3, atol=0.005)
    assert res["fun"] == after.item() < before.item()
    np.testing.assert_array_equal(initial, pose.coords)
    np.testing.assert_array_equal(initial[~movable], res["x"][~movable])
    np.testing.assert_array_equal(grad[movable], res["grad"][movable])
    np.testing.assert_array_equal(0, res["grad"][~movable])
