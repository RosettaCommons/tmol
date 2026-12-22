"""Parametrized kinematics, AD, Cartesian/kinematic minimizers, and FastRelax tests."""

from __future__ import annotations

import numpy as np
import pytest

from tests.data import DATA, read_text
from tmol_core.kinematics.fold_forest import EdgeType
from tmol_core.kinematics import NodeType
from tmol_core.runtime import to_numpy

from .execution import assert_fd
from .pose import pdb_fragment
from .molecules import BACKBONE_CASES, DOMAIN_CASES


@pytest.fixture
def six_residues(api, device, ubiquitin):
    fragment = ubiquitin(6)
    return api.PoseStackBuilder.from_poses([fragment, fragment], device=device)


@pytest.fixture
def jagged(api, device, ubiquitin):
    return api.PoseStackBuilder.from_poses(
        [ubiquitin(n) for n in (4, 6, 5)], device=device
    )


def _assert_roundtrip(backend, pose, edges=None, *, tolerance=1e-5):
    _, coords, refold = backend.forest_coordinates(pose, edges)
    xyz = backend.array(coords)
    assert xyz.device == pose.device
    backend.assert_close(xyz, refold(xyz), rtol=tolerance, atol=tolerance)


def test_get_scans_for_two_copies_of_6_res_ubq_H(backend, six_residues, ff_2ubq_6res_H):
    _assert_roundtrip(backend, six_residues, ff_2ubq_6res_H)


def test_get_scans_for_two_copies_of_6_res_ubq_U(backend, six_residues, ff_2ubq_6res_U):
    _assert_roundtrip(backend, six_residues, ff_2ubq_6res_U)


def test_get_scans_for_two_copies_of_6_res_ubq_K(backend, six_residues, ff_2ubq_6res_K):
    _assert_roundtrip(backend, six_residues, ff_2ubq_6res_K)


def test_kinmodule_construction_for_jagged_stack_H(
    backend, jagged, ff_3_jagged_ubq_465res_H
):
    _assert_roundtrip(backend, jagged, ff_3_jagged_ubq_465res_H)


def test_kinmodule_construction_for_jagged_stack_star(
    backend, jagged, ff_3_jagged_ubq_465res_star
):
    _assert_roundtrip(backend, jagged, ff_3_jagged_ubq_465res_star)


def test_inverse_forward_kin_roundtrip_with_collinear_frame(
    backend, six_residues, ff_2ubq_6res_H
):
    """Preserve phi_c when a nearly collinear bond needs a substitute frame."""
    forest, xyz, refold = backend.forest_coordinates(six_residues, ff_2ubq_6res_H)
    parent = to_numpy(forest.parent)
    grandparent = parent[parent]
    children = np.bincount(parent[1:], minlength=len(parent))
    candidates = (
        (to_numpy(forest.doftype) == NodeType.bond)
        & (children > 0)
        & (parent > 0)
        & (grandparent > 0)
        & (to_numpy(forest.frame_x) == np.arange(len(parent)))
        & (to_numpy(forest.frame_y) == parent)
        & (to_numpy(forest.frame_z) == grandparent)
    )
    k = np.flatnonzero(candidates)[0]
    p, g = parent[k], grandparent[k]
    # Stay inside the collinearity guard but outside the zero-angle special case.
    axis = xyz[p] - xyz[g]
    axis /= np.linalg.norm(axis)
    perp = np.cross(axis, np.array([0, 0, 1], np.float32))
    direction = axis + 0.005 * perp / np.linalg.norm(perp)
    xyz[k] = xyz[p] + direction / np.linalg.norm(direction) * np.linalg.norm(
        xyz[k] - xyz[p]
    )
    coords = backend.array(xyz)
    backend.assert_close(coords, refold(coords), rtol=1e-4, atol=1e-4)


def test_kin_module_for_lone_ion_chain(backend, api, device, ubq_pdb):
    """A calcium ion at a chain root has no other atoms to define a jump frame."""
    lines = [
        line
        for line in ubq_pdb.splitlines()
        if line.startswith("ATOM") and int(line[22:26]) <= 6
    ]
    lines.append(
        "HETATM 9999 CA    CA B 101      60.000  60.000  60.000  1.00  0.00"
        "          CA"
    )
    pose = api.pose_stack_from_file(
        "\n".join(lines + ["END"]) + "\n",
        device=device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    _assert_roundtrip(backend, pose, tolerance=1e-4)


@pytest.mark.parametrize(
    "name,case",
    [
        ("canonical", BACKBONE_CASES["canonical"]),
        ("cyclic", BACKBONE_CASES["cyclic"]),
        ("ligand", DOMAIN_CASES["ligand"]),
        ("mixed_batch", DOMAIN_CASES["mixed_batch"]),
    ],
)
def test_kinematics_forward_inverse_and_dof_ad(backend, api, name, case):
    """Check reconstruction and directional derivatives of the movable DOFs."""
    backend.molecule(case, terms=())
    backend.use_beta2016()
    pose = backend.pose
    mm = api.MoveMap.from_pose_stack(pose)
    mm.move_all_sc = True
    dofs, mask, bound = backend.bind_kinematics(pose, mm)
    assert mask.shape == dofs.shape and dofs.shape[1] == 6 and len(dofs) > 0
    np.testing.assert_allclose(
        to_numpy(bound(dofs)), to_numpy(pose.coords), rtol=1e-4, atol=2e-3
    )
    scorer = backend.score_function.render_whole_pose_scoring_module(pose)

    def loss(x):
        return scorer(bound(x)).sum()

    val, grad = backend.scalar_value_and_grad(loss, dofs)
    assert np.isfinite(val) and np.isfinite(grad).all()
    if np.linalg.norm(grad) > 1e-4:
        active = to_numpy(mask) & (grad != 0)
        assert_fd(
            loss,
            dofs,
            grad,
            seed=77,
            step=2e-3,
            device=backend.device,
            mask=active if active.any() else grad != 0,
        )


def test_cartesian_minimization_rejects_block_mask(api, six_residues):
    pose = six_residues
    score = api.beta2016_score_function(device=pose.device)
    mask = pose.block_coord_offset > 0
    with pytest.raises(ValueError, match="coord_mask"):
        api.run_cart_min(pose, score, coord_mask=mask, optimizer_kwargs={"max_iter": 1})


@pytest.mark.parametrize("optimizer", ("armijo", "strong_wolfe"))
def test_cartesian_minimization_full_and_partial_mask(backend, optimizer):
    """Verify full and masked Cartesian minimization lowers energy & preserves frozen atoms."""
    mod = backend.api()
    pose = mod.pose_stack_from_file(
        str(DATA / "pdb/1ubq.pdb"),
        device=backend.device,
        residue_start=0,
        residue_end=10,
    )
    sfxn = mod.beta2016_score_function(device=backend.device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e0 = float(scorer(pose.coords).sum())
    kw = (
        backend.strong_wolfe()
        if optimizer == "strong_wolfe"
        else {"optimizer_kwargs": {"max_iter": 10}}
    )
    if backend.framework == "jax":
        full_pose, res = mod.run_cart_min(pose, sfxn, return_result=True, **kw)
        assert np.isfinite(float(res["fun"]))
        if optimizer == "armijo":
            bare = mod.run_cart_min(pose, sfxn, **kw)
            # CUDA atomic reductions also vary across identical full runs.
            np.testing.assert_allclose(
                np.asarray(bare.coords),
                np.asarray(full_pose.coords),
                rtol=0,
                atol=3e-5 if backend.device.platform == "gpu" else 0,
            )
    else:
        full_pose = mod.run_cart_min(pose, sfxn, **kw)
    e1 = float(scorer(full_pose.coords).sum())
    assert np.isfinite(e1) and e1 <= e0 + 1e-3

    mask = np.zeros(pose.coords.shape[:2], dtype=bool)
    mask[0, :30] = True
    # Also exercise JAX's per-coordinate mask on the strong Wolfe path.
    selection = mask
    if optimizer == "strong_wolfe" and backend.framework == "jax":
        selection = np.repeat(mask[..., None], 3, axis=-1)
    part = mod.run_cart_min(pose, sfxn, coord_mask=backend.array(selection), **kw)
    assert float(scorer(part.coords).sum()) <= e0 + 1e-3
    np.testing.assert_array_equal(
        backend.numpy(part.coords)[~mask], backend.numpy(pose.coords)[~mask]
    )


@pytest.mark.parametrize(
    "steps,fixed,expected",
    [(1, False, "0/2"), (1, True, "unchecked"), (0, False, "unchecked")],
)
def test_cart_min_reports_final_mobile_gradient(
    api, backend, six_residues, capsys, steps, fixed, expected
):
    mask = np.zeros(six_residues.coords.shape[:2], dtype=bool)
    mask[:, 0] = True
    sfxn = api.beta2016_score_function(device=backend.device)
    result = api.run_cart_min(
        six_residues,
        sfxn,
        coord_mask=backend.array(mask),
        optimizer_kwargs={"max_iter": steps, "gradtol": 0.0, "fixed_iterations": fixed},
        verbose=True,
    )
    output = capsys.readouterr().out
    assert "gradtol=0.0" in output and f"converged={expected}" in output
    reported = float(output.split("max_grad=")[-1].split()[0])
    score = sfxn.render_whole_pose_scoring_module(result)
    _, grad = backend.scorer_value_and_grad(score, result.coords)
    assert reported == pytest.approx(np.abs(grad[mask]).max(), rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("relpath", ("pdb/1ubq.pdb", "pdb/cyclic_peptide_1jbl.pdb"))
def test_kinematic_minimization_and_fast_relax(backend, relpath):
    """Verify run_kin_min and fast_relax on linear and cyclic poses."""
    mod = backend.api()
    kw = {"residue_start": 0, "residue_end": 10} if "1ubq" in relpath else {}
    pose = mod.pose_stack_from_file(str(DATA / relpath), device=backend.device, **kw)
    sfxn = mod.beta2016_score_function(device=backend.device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e0 = float(scorer(pose.coords).sum())
    mm = mod.MoveMap.from_pose_stack(pose)
    mm.move_all_sc = True
    kin_out = mod.run_kin_min(
        pose,
        sfxn,
        mod.FoldForest.reasonable_fold_forest(pose),
        mm,
        optimizer_kwargs={"max_iter": 8},
    )
    e_kin = float(scorer(kin_out.coords).sum())
    assert np.isfinite(e_kin) and e_kin <= e0 + 1e-2
    if "1ubq" in relpath:
        rel = mod.fast_relax(pose, sfxn, seed=11, num_repeats=1, schedule=[0.5, 1.0])
        # Score the repacked topology with the original objective.
        final = float(sfxn.render_whole_pose_scoring_module(rel)(rel.coords).sum())
        assert np.isfinite(final) and final <= e0 + 1e-3
        assert float(scorer(pose.coords).sum()) == pytest.approx(e0, abs=1e-3)


def test_stalled_armijo_segments_do_not_converge_with_their_neighbors(backend):
    # The first two minima round to 32 in float32. Adding a constant must
    # not turn a rejected step into convergence. The third starts at rest.
    x = backend.array([32, 32, 32, 33], np.float32)
    curvature = backend.array([1e8, 1e8, 1e8, 1], np.float32)
    slope = backend.array([50, 50, 0, 0], np.float32)
    offset = backend.array([-2000, 0, -2000, 0], np.float32)

    def energy(position):
        y = position - 32
        return curvature * y**2 + slope * y + offset

    if backend.framework == "torch":
        from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

        opt = LBFGS_Armijo([x.requires_grad_()], segment_ids=backend.array(range(4)))

        def closure():
            opt.zero_grad()
            loss = energy(x)
            loss.sum().backward()
            return loss

        opt.step(closure)
        state = opt.state[x]
    else:
        from tmol_jax.optimization import armijo_minimize

        state = armijo_minimize(energy, x, segment_ids=np.arange(4))
        x = state["x"]
    np.testing.assert_array_equal(to_numpy(x), [32, 32, 32, 32])
    np.testing.assert_array_equal(
        to_numpy(state["converged"]), [False, False, True, True]
    )
    np.testing.assert_array_equal(
        to_numpy(state["stalled"]), [True, True, False, False]
    )


def _check_armijo_settings(backend, **settings):
    x = backend.array([1], dtype=np.float32)
    if backend.framework == "torch":
        from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

        LBFGS_Armijo([x.requires_grad_()], **settings)
    else:
        from tmol_jax.optimization import armijo_minimize

        armijo_minimize(lambda x: (x * x).sum(), x, **settings)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_value_only_line_search_requires_bool(backend, value):
    with pytest.raises(TypeError, match="value_only_line_search must be bool"):
        _check_armijo_settings(backend, value_only_line_search=value)


@pytest.mark.parametrize("patience", [0, -1, 0.5, 2.0, True, None])
def test_lbfgs_rejects_invalid_patience(backend, patience):
    with pytest.raises(ValueError, match="patience must be a positive integer"):
        _check_armijo_settings(backend, patience=patience)


@pytest.mark.parametrize("name", ["rtol", "atol", "gradtol"])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_lbfgs_rejects_invalid_tolerances(backend, name, value):
    with pytest.raises(ValueError, match=f"{name} must be None or a finite"):
        _check_armijo_settings(backend, **{name: value})


@pytest.mark.parametrize("split", (0, 2))
@pytest.mark.jax_only
def test_short_armijo_checkpoint_resumes(backend, split):
    import jax.numpy as jnp
    from tmol_jax.optimization import armijo_minimize

    def objective(x):
        return (x**2 * jnp.array([0.25, 1.5, 3.0], dtype=x.dtype)).sum(axis=1)

    x = jnp.array([[3.0, -2.0, 1.0], [1.0, 4.0, -3.0]], dtype=jnp.float32)
    settings = dict(
        history_size=8,
        fixed_iterations=True,
        atol=None,
        segment_ids=np.repeat([[0], [1]], 3, axis=1),
    )
    expected = armijo_minimize(objective, x, max_iter=6, **settings)
    first = armijo_minimize(objective, x, max_iter=split, **settings)
    resumed = armijo_minimize(
        objective, first["x"], max_iter=6 - split, checkpoint=first["checkpoint"]
    )
    assert resumed["n_iter"] == expected["n_iter"] == 6
    np.testing.assert_allclose(resumed["x"], expected["x"], atol=1e-5)
    np.testing.assert_allclose(resumed["fun"], expected["fun"], atol=1e-5)


def _real_edges(fold_forest, pose_idx):
    """Return the set of (type, start, end) tuples for all real edges in a pose."""
    return {
        (EdgeType(int(e[0])), int(e[1]), int(e[2]))
        for e in fold_forest.edges[pose_idx]
        if e[0] != -1
    }


def _check_jump_indices(fold_forest, pose_idx):
    """Assert that jump indices form a valid 0..n_jumps-1 assignment.

    Only true jumps are numbered; a root jump is identified by its downstream
    block and carries -1, so numbering one would leave a gap in the jump
    indices that validate_fold_forest rejects.
    """
    edges = fold_forest.edges[pose_idx, : fold_forest.n_edges[pose_idx]]
    jumps = edges[edges[:, 0] == EdgeType.jump, 3]
    assert sorted(jumps) == list(range(len(jumps)))
    assert np.all(edges[edges[:, 0] == EdgeType.root_jump, 3] == -1)


@pytest.fixture
def pertuzumab(api, device):
    return pdb_fragment(api, read_text(DATA / "pdb/1s78.pdb"), device)


def test_reasonable_fold_forest_smoke(api, device, pertuzumab):
    pose_stack = api.PoseStackBuilder.from_poses([pertuzumab], device=device)
    fold_forest = api.FoldForest.reasonable_fold_forest(pose_stack)
    assert fold_forest.n_edges.shape[0] == pose_stack.n_poses
    assert fold_forest.max_n_edges == 6


def test_jagged_reasonable_fold_forest(api, device, ubiquitin, pertuzumab):
    pose_stack = api.PoseStackBuilder.from_poses(
        [ubiquitin(), pertuzumab], device=device
    )
    fold_forest = api.FoldForest.reasonable_fold_forest(pose_stack)
    assert fold_forest.n_edges.shape[0] == pose_stack.n_poses
    assert fold_forest.max_n_edges == 6
    assert fold_forest.n_edges[0] == 2
    assert fold_forest.n_edges[1] == 6

    # Pose 0: ubiquitin — one polymer chain 0..75, one root-jump
    assert _real_edges(fold_forest, 0) == {
        (EdgeType.polymer, 0, 75),
        (EdgeType.root_jump, -1, 0),
    }
    _check_jump_indices(fold_forest, 0)

    # Pose 1: erbb2 + pertuzumab — three disconnected polymer chains
    assert _real_edges(fold_forest, 1) == {
        (EdgeType.polymer, 0, 554),
        (EdgeType.root_jump, -1, 0),
        (EdgeType.polymer, 555, 768),
        (EdgeType.root_jump, -1, 555),
        (EdgeType.polymer, 769, 990),
        (EdgeType.root_jump, -1, 769),
    }
    _check_jump_indices(fold_forest, 1)


def test_run_kin_min_smoke(api, device, jagged, ff_3_jagged_ubq_465res_H):
    forest = api.FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
    sfxn = api.beta2016_score_function(device=device)
    moves = api.MoveMap.from_pose_stack(jagged)
    moves.move_all_jumps = True
    moves.move_all_named_torsions = True
    score = sfxn.render_whole_pose_scoring_module(jagged)
    initial = score(jagged.coords)
    minimized = api.run_kin_min(jagged, sfxn, forest, moves)
    assert bool((score(minimized.coords) < initial).all())


def test_run_cart_min_smoke(api, backend, device, jagged):
    sfxn = api.beta2016_score_function(device=device)
    score = sfxn.render_whole_pose_scoring_module(jagged)
    initial = score(jagged.coords)
    minimized = api.run_cart_min(
        jagged, sfxn, cuda_graph=backend.requested_device == "cuda"
    )
    assert bool((score(minimized.coords) < initial).all())
