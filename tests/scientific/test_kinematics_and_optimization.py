"""Parametrized kinematics, AD, Cartesian/kinematic minimizers, and FastRelax tests."""

from __future__ import annotations

import numpy as np
import pytest

from tests.data import DATA, read_text
from tmol_core.kinematics import NodeType
from tmol_core.kinematics.fold_forest import EdgeType
from tmol_core.runtime import to_numpy

from .execution import assert_fd
from .molecules import BACKBONE_CASES, DOMAIN_CASES
from .pose import pdb_fragment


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


@pytest.mark.parametrize(
    "pose_fixture, edges_fixture",
    [
        ("six_residues", "ff_2ubq_6res_H"),
        ("six_residues", "ff_2ubq_6res_U"),
        ("six_residues", "ff_2ubq_6res_K"),
        ("jagged", "ff_3_jagged_ubq_465res_H"),
        ("jagged", "ff_3_jagged_ubq_465res_star"),
    ],
    ids=["2ubq_H", "2ubq_U", "2ubq_K", "jagged_H", "jagged_star"],
)
def test_kinmodule_roundtrip_for_fold_forests(
    backend, request, pose_fixture, edges_fixture
):
    _assert_roundtrip(
        backend,
        request.getfixturevalue(pose_fixture),
        request.getfixturevalue(edges_fixture),
    )


def test_inverse_forward_kin_roundtrip_collinear(backend, six_residues, ff_2ubq_6res_H):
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
    axis = xyz[p] - xyz[g]
    axis /= np.linalg.norm(axis)
    perp = np.cross(axis, np.array([0, 0, 1], np.float32))
    direction = axis + 0.005 * perp / np.linalg.norm(perp)
    xyz[k] = xyz[p] + direction / np.linalg.norm(direction) * np.linalg.norm(
        xyz[k] - xyz[p]
    )
    coords = backend.array(xyz)
    backend.assert_close(coords, refold(coords), rtol=1e-4, atol=1e-4)


def test_inverse_forward_kin_roundtrip_lone_ion(backend, api, device, ubq_pdb):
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
def test_cartesian_minimization_full_and_partial(backend, optimizer):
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
    selection = (
        np.repeat(mask[..., None], 3, axis=-1)
        if optimizer == "strong_wolfe" and backend.framework == "jax"
        else mask
    )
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
        final = float(sfxn.render_whole_pose_scoring_module(rel)(rel.coords).sum())
        assert np.isfinite(final) and final <= e0 + 1e-3
        assert float(scorer(pose.coords).sum()) == pytest.approx(e0, abs=1e-3)


def test_stalled_armijo_segments_do_not_converge_with_their_neighbors(backend):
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


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        *(
            (
                {"value_only_line_search": v},
                TypeError,
                "value_only_line_search must be bool",
            )
            for v in (None, 0, 1, "true")
        ),
        *(
            ({"patience": p}, ValueError, "patience must be a positive integer")
            for p in (0, -1, 0.5, 2.0, True, None)
        ),
        *(
            ({name: val}, ValueError, f"{name} must be None or a finite")
            for name in ("rtol", "atol", "gradtol")
            for val in (-1, float("nan"), float("inf"))
        ),
    ],
)
def test_lbfgs_rejects_invalid_settings(backend, kwargs, exc, match):
    x = backend.array([1], dtype=np.float32)
    if backend.framework == "torch":
        from tmol.optimization._lbfgs_armijo import LBFGS_Armijo

        param = x.requires_grad_()
        with pytest.raises(exc, match=match):
            LBFGS_Armijo([param], **kwargs)
    else:
        from tmol_jax.optimization import armijo_minimize

        with pytest.raises(exc, match=match):
            armijo_minimize(lambda v: (v * v).sum(), x, **kwargs)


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


def test_reasonable_fold_forest_single(api, device):
    pertuzumab = pdb_fragment(api, read_text(DATA / "pdb/1s78.pdb"), device)
    single_stack = api.PoseStackBuilder.from_poses([pertuzumab], device=device)
    single_ff = api.FoldForest.reasonable_fold_forest(single_stack)
    assert single_ff.n_edges.shape[0] == single_stack.n_poses
    assert single_ff.max_n_edges == 6


def test_reasonable_fold_forest_jagged(api, device, ubiquitin):
    pertuzumab = pdb_fragment(api, read_text(DATA / "pdb/1s78.pdb"), device)
    pose_stack = api.PoseStackBuilder.from_poses(
        [ubiquitin(), pertuzumab], device=device
    )
    ff = api.FoldForest.reasonable_fold_forest(pose_stack)
    assert ff.n_edges.shape[0] == pose_stack.n_poses and ff.max_n_edges == 6
    assert ff.n_edges[0] == 2 and ff.n_edges[1] == 6

    expected = [
        {(EdgeType.polymer, 0, 75), (EdgeType.root_jump, -1, 0)},
        {
            (EdgeType.polymer, 0, 554),
            (EdgeType.root_jump, -1, 0),
            (EdgeType.polymer, 555, 768),
            (EdgeType.root_jump, -1, 555),
            (EdgeType.polymer, 769, 990),
            (EdgeType.root_jump, -1, 769),
        },
    ]
    for pose_idx, exp_edges in enumerate(expected):
        real_edges = {
            (EdgeType(int(e[0])), int(e[1]), int(e[2]))
            for e in ff.edges[pose_idx]
            if e[0] != -1
        }
        assert real_edges == exp_edges
        edges = ff.edges[pose_idx, : ff.n_edges[pose_idx]]
        jumps = edges[edges[:, 0] == EdgeType.jump, 3]
        assert sorted(jumps) == list(range(len(jumps)))
        assert np.all(edges[edges[:, 0] == EdgeType.root_jump, 3] == -1)


@pytest.mark.parametrize("kinematic", [False, True], ids=["cart", "kin"])
def test_jagged_minimization_smoke(
    api, backend, device, jagged, ff_3_jagged_ubq_465res_H, kinematic
):
    sfxn = api.beta2016_score_function(device=device)
    score = sfxn.render_whole_pose_scoring_module(jagged)
    initial = score(jagged.coords)
    if kinematic:
        forest = api.FoldForest.from_edges(ff_3_jagged_ubq_465res_H)
        moves = api.MoveMap.from_pose_stack(jagged)
        moves.move_all_jumps = moves.move_all_named_torsions = True
        minimized = api.run_kin_min(jagged, sfxn, forest, moves)
    else:
        minimized = api.run_cart_min(
            jagged, sfxn, cuda_graph=backend.requested_device == "cuda"
        )
    assert bool((score(minimized.coords) < initial).all())
