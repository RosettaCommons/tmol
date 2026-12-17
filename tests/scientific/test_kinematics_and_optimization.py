"""Parametrized kinematics, AD, Cartesian/kinematic minimizers, and FastRelax tests."""

from __future__ import annotations

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.kinematics import NodeType
from tmol_core.runtime import to_numpy

from .execution import assert_fd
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
    actual = refold(backend.array(coords))
    assert actual.device == pose.device
    np.testing.assert_allclose(
        to_numpy(actual), coords, rtol=tolerance, atol=tolerance, strict=True
    )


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
    actual = refold(backend.array(xyz))
    np.testing.assert_allclose(to_numpy(actual), xyz, rtol=1e-4, atol=1e-4, strict=True)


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
        assert np.isfinite(
            float(sfxn.render_whole_pose_scoring_module(rel)(rel.coords).sum())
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
