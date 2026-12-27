"""JAX live and archived WholePosePlan modality coverage and VJP parity."""

from __future__ import annotations

import numpy as np
import pytest

from tests.data import DATA
from tmol_core.scoring.plan import (
    PLAN_CONSTRAINT,
    PLAN_DISULFIDE,
    PLAN_METAL,
    PLAN_NA_TORSION,
)


def _constrained_ubq_jax(api, device):
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm, ConstraintSet

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    cs = ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        np.array([[[0, 0, 1], [0, 10, 1]]], dtype=np.int32),
        jnp.array([[8.0, 0.5]], dtype=jnp.float32),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_angle,
        np.array([[[0, 1, 1], [0, 2, 1], [0, 3, 1]]], dtype=np.int32),
        jnp.array([[1.8, 0.2]], dtype=jnp.float32),
    )
    target = np.asarray(pose.coords[0, 1]) + np.array(
        [0.5, -0.3, 0.2], dtype=np.float32
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic_coordinate,
        np.array([[[0, 0, 1]]], dtype=np.int32),
        jnp.array(
            [[0.2, float(target[0]), float(target[1]), float(target[2]), 0.5]],
            dtype=jnp.float32,
        ),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.bounded,
        np.array(
            [
                [[0, 0, 1], [0, 1, 1]],
                [[0, 0, 1], [0, 5, 1]],
                [[0, 0, 1], [0, 15, 1]],
                [[0, 0, 1], [0, 30, 1]],
            ],
            dtype=np.int32,
        ),
        jnp.array(
            [
                [5.0, 10.0, 0.5, 1.0],
                [1.0, 25.0, 0.5, 1.0],
                [1.0, 8.0, 40.0, 1.0],
                [1.0, 5.0, 0.5, 1.0],
            ],
            dtype=jnp.float32,
        ),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.circularharmonic,
        np.array([[[0, 4, 0], [0, 4, 1], [0, 4, 2], [0, 5, 0]]], dtype=np.int32),
        jnp.array([[1.0, 0.3, 0.1]], dtype=jnp.float32),
    )
    cs = cs.add_constraints(
        ConstraintEnergyTerm.coordinate_flatbottom,
        np.array([[[0, 2, 1]], [[0, 3, 1]]], dtype=np.int32),
        jnp.array(
            [
                [float(target[0]), float(target[1]), float(target[2]), 2.0, 0.1],
                [float(target[0]), float(target[1]), float(target[2]), 2.0, 100.0],
            ],
            dtype=jnp.float32,
        ),
    )
    return pose.replace(constraint_set=cs)


def _reference_energy_and_grad(scorer, coords):
    import jax

    def per_channel_total(x):
        return scorer(x, sum_terms=False, apply_weights=True).sum(axis=0)

    e_ref, g_ref = jax.value_and_grad(lambda x: per_channel_total(x).sum())(coords)
    return np.asarray(per_channel_total(coords)), np.asarray(g_ref)


@pytest.mark.jax_only
@pytest.mark.parametrize(
    "fixture_path,with_constraints,prepare_ligands,expected_bit",
    [
        ("pdb/3plc.pdb", False, False, PLAN_DISULFIDE),
        ("pdb/1bna.pdb", False, False, PLAN_NA_TORSION),
        ("metal_fixtures/zn_tetrahedral_3ks3.cif.zst", False, True, PLAN_METAL),
        ("pdb/1ubq.pdb", True, False, PLAN_CONSTRAINT),
    ],
)
def test_jax_live_whole_pose_plan_modalities(
    api,
    device,
    default_database,
    fixture_path,
    with_constraints,
    prepare_ligands,
    expected_bit,
):
    from tmol_jax.score.score_function import _build_whole_pose_plan
    from tmol_jax.score.terms import prepare_nonbonded

    if with_constraints:
        pose = _constrained_ubq_jax(api, device)
        param_db = default_database
    else:
        pose, ctx = api.pose_stack_from_file(
            DATA / fixture_path,
            device=device,
            prepare_ligands=prepare_ligands,
            optimize_hydrogens=False,
            return_context=True,
        )
        param_db = ctx.parameter_database
    sfxn = api.beta2016_score_function(param_db=param_db, device=device)
    if with_constraints:
        sfxn.set_weight(api.ScoreType.constraint, 1.0)

    fused_terms = sfxn._fused_nonbonded_terms()
    entries = sfxn._setup(pose, omit=fused_terms)
    fused_state = prepare_nonbonded(pose, fused_terms) if fused_terms else None
    whole_plan = _build_whole_pose_plan(pose, entries, fused_state, None)
    assert whole_plan is not None
    _, _, plan_mask, _, _, extra_entries = whole_plan
    assert plan_mask & expected_bit
    assert extra_entries == ()

    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e_plan, g_plan = scorer.value_and_grad()(pose.coords)
    e_ref, g_ref = _reference_energy_and_grad(scorer, pose.coords)
    np.testing.assert_allclose(np.asarray(e_plan), e_ref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_plan), g_ref, rtol=1e-4, atol=5e-4)


@pytest.mark.jax_only
def test_jax_live_whole_pose_plan_custom_constraint_fallback(
    api, device, default_database
):
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintSet
    from tmol_jax.score.score_function import _build_whole_pose_plan
    from tmol_jax.score.terms import prepare_nonbonded

    def custom_cst(atoms, params):
        return jnp.sum((atoms[:, 0] - atoms[:, 1]) ** 2, axis=-1) * params[:, 0]

    ubq = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    cs = ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        custom_cst,
        np.array([[[0, 0, 1], [0, 1, 1]]], dtype=np.int32),
        jnp.array([[0.5]], dtype=jnp.float32),
    )
    pose = ubq.replace(constraint_set=cs)
    sfxn = api.beta2016_score_function(param_db=default_database, device=device)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)

    fused_terms = sfxn._fused_nonbonded_terms()
    entries = sfxn._setup(pose, omit=fused_terms)
    fused_state = prepare_nonbonded(pose, fused_terms) if fused_terms else None
    whole_plan = _build_whole_pose_plan(pose, entries, fused_state, None)
    assert whole_plan is not None
    _, _, plan_mask, _, _, extra_entries = whole_plan
    assert not (plan_mask & PLAN_CONSTRAINT)
    assert len(extra_entries) == 1

    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e_plan, g_plan = scorer.value_and_grad()(pose.coords)
    e_ref, g_ref = _reference_energy_and_grad(scorer, pose.coords)
    np.testing.assert_allclose(np.asarray(e_plan), e_ref, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(g_plan), g_ref, rtol=1e-4, atol=5e-4)


@pytest.mark.jax_only
@pytest.mark.parametrize(
    "fixture_path,prepare_ligands,na_only,expected_bit",
    [
        ("pdb/3plc.pdb", False, False, PLAN_DISULFIDE),
        ("metal_fixtures/zn_tetrahedral_3ks3.cif.zst", True, False, PLAN_METAL),
        ("pdb/1bna.pdb", False, False, PLAN_NA_TORSION),
        ("pdb/1bna.pdb", False, True, PLAN_NA_TORSION),
    ],
)
def test_jax_archived_whole_pose_plan_modalities(
    api,
    device,
    fixture_path,
    prepare_ligands,
    na_only,
    expected_bit,
):
    import jax.numpy as jnp

    pose, ctx = api.pose_stack_from_file(
        DATA / fixture_path,
        device=device,
        prepare_ligands=prepare_ligands,
        optimize_hydrogens=False,
        return_context=True,
    )
    if na_only:
        sfxn = api.ScoreFunction(param_db=ctx.parameter_database, device=device)
        sfxn.set_weight(api.ScoreType.na_torsion, 1.0)
        sfxn.set_weight(api.ScoreType.na_torsion_well, 1.0)
    else:
        sfxn = api.beta2016_score_function(
            param_db=ctx.parameter_database, device=device
        )

    bound = api.score.EnergyTensorPlan.from_pose(
        pose, scorer=sfxn, optimize_hydrogens=False
    ).bind(device=device, dtype=jnp.float32)
    inner = bound.scorer
    assert inner._has_plan is True
    assert inner._plan_term_mask & expected_bit
    assert inner._extra_specs == []

    e_arch, g_arch = inner.eval_eager(
        pose.coords, needs_grad=True, sum_terms=True, apply_weights=True
    )
    live = sfxn.render_whole_pose_scoring_module(pose)
    e_live, g_live = live.value_and_grad()(pose.coords)
    np.testing.assert_allclose(
        np.asarray(e_arch), np.asarray(e_live), rtol=1e-5, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(g_arch), np.asarray(g_live), rtol=1e-4, atol=5e-4
    )


@pytest.mark.jax_only
def test_jax_whole_pose_plan_bounded_fp64_cutoff_and_tail(
    api, device, default_database
):
    """Mixed WholePosePlan bounded constraints match JAX eager in fp64."""
    import jax
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm, ConstraintSet
    from tmol_jax.score.score_function import _build_whole_pose_plan

    if not jax.config.x64_enabled:
        pytest.skip("fp64 bounded parity test requires jax_enable_x64=True")

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    coords = np.asarray(pose.coords, dtype=np.float64).copy()
    off0 = int(pose.block_coord_offset[0, 0])
    off1 = int(pose.block_coord_offset[0, 1])
    off2 = int(pose.block_coord_offset[0, 2])
    origin = coords[0, off0 + 1].copy()
    coords[0, off1 + 1] = origin + np.array([1.15, 0.0, 0.0], dtype=np.float64)
    coords[0, off2 + 1] = origin + np.array([2.5, 0.0, 0.0], dtype=np.float64)
    coords_j = jax.device_put(jnp.asarray(coords, dtype=jnp.float64), device=device)

    cs = ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.bounded,
        np.array([[[0, 0, 1], [0, 1, 1]], [[0, 0, 1], [0, 2, 1]]], dtype=np.int32),
        jnp.array([[0.5, 1.0, 0.3, 2.0], [0.5, 1.0, 0.3, 1.2]], dtype=jnp.float32),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = api.ScoreFunction(param_db=default_database, device=device)
    sfxn.set_weight(api.ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)

    entries = sfxn._setup(pose)
    whole_plan = _build_whole_pose_plan(pose, entries, None, None)
    assert whole_plan is not None
    _, _, plan_mask, _, _, extra_entries = whole_plan
    assert plan_mask & PLAN_CONSTRAINT
    assert extra_entries == ()

    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e_plan, g_plan = scorer.value_and_grad()(coords_j)
    e_ref, g_ref = _reference_energy_and_grad(scorer, coords_j)
    np.testing.assert_allclose(np.asarray(e_plan), e_ref, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(np.asarray(g_plan), g_ref, rtol=1e-12, atol=1e-11)


@pytest.mark.jax_only
@pytest.mark.parametrize("mixed", [False, True])
def test_jax_whole_pose_plan_grad_wrt_constraint_params(
    api, device, default_database, mixed
):
    """jax.grad differentiates summed scores w.r.t. traced constraint parameters."""
    import jax
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm, ConstraintSet

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    coords = np.asarray(pose.coords, dtype=np.float32).copy()
    off0 = int(pose.block_coord_offset[0, 0])
    off1 = int(pose.block_coord_offset[0, 1])
    coords[0, off1 + 1] = coords[0, off0 + 1] + np.array(
        [1.15, 0.0, 0.0], dtype=np.float32
    )
    coords_j = jax.device_put(jnp.asarray(coords, dtype=jnp.float32), device=device)
    atoms = np.array([[[0, 0, 1], [0, 1, 1]]], dtype=np.int32)
    params = jax.device_put(jnp.array([[1.0, 0.3]], dtype=jnp.float32), device=device)

    sfxn = api.ScoreFunction(param_db=default_database, device=device)
    if mixed:
        sfxn.set_weight(api.ScoreType.cart_lengths, 0.1)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)

    def _loss(p, *, sum_terms):
        cs = ConstraintSet.create_empty(n_poses=1, device=device)
        cs = cs.add_constraints(ConstraintEnergyTerm.harmonic, atoms, p)
        scorer = sfxn.render_whole_pose_scoring_module(
            pose.replace(constraint_set=cs), sum_terms=sum_terms
        )
        return scorer(coords_j).sum()

    g_sum = jax.grad(lambda p: _loss(p, sum_terms=True))(params)
    g_decomp = jax.grad(lambda p: _loss(p, sum_terms=False))(params)
    expected = np.array([[-3.333333, -1.6666665]], dtype=np.float32)
    np.testing.assert_allclose(
        np.asarray(g_sum), np.asarray(g_decomp), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(np.asarray(g_sum), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.jax_only
def test_jax_constraint_only_preserves_coordinate_hvp(api, device, default_database):
    """Constraint-only JAX scoring stays pure JAX and preserves coordinate HVPs."""
    import jax
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm, ConstraintSet
    from tmol_jax.score.score_function import _build_whole_pose_plan

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    coords = np.asarray(pose.coords, dtype=np.float32).copy()
    off0 = int(pose.block_coord_offset[0, 0])
    off1 = int(pose.block_coord_offset[0, 1])
    coords[0, off1 + 1] = coords[0, off0 + 1] + np.array(
        [1.15, 0.0, 0.0], dtype=np.float32
    )
    coords_j = jax.device_put(jnp.asarray(coords, dtype=jnp.float32), device=device)

    cs = ConstraintSet.create_empty(n_poses=1, device=device)
    cs = cs.add_constraints(
        ConstraintEnergyTerm.harmonic,
        np.array([[[0, 0, 1], [0, 1, 1]]], dtype=np.int32),
        jnp.array([[1.0, 0.3]], dtype=jnp.float32),
    )
    pose = pose.replace(constraint_set=cs)
    sfxn = api.ScoreFunction(param_db=default_database, device=device)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)

    entries = sfxn._setup(pose)
    assert _build_whole_pose_plan(pose, entries, None, None) is None

    scorer = sfxn.render_whole_pose_scoring_module(pose)
    tangent = np.zeros_like(coords)
    tangent[0, off0 + 1, 0] = 1.0
    tangent_j = jax.device_put(jnp.asarray(tangent, dtype=jnp.float32), device=device)

    _, hvp_sum = jax.jvp(
        jax.grad(lambda x: scorer(x, sum_terms=True).sum()),
        (coords_j,),
        (tangent_j,),
    )
    _, hvp_decomp = jax.jvp(
        jax.grad(lambda x: scorer(x, sum_terms=False).sum()),
        (coords_j,),
        (tangent_j,),
    )
    np.testing.assert_allclose(
        np.asarray(hvp_sum), np.asarray(hvp_decomp), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        float(hvp_sum[0, off0 + 1, 0]), 22.22222046, rtol=1e-5, atol=1e-5
    )
