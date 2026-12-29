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

_allclose = np.testing.assert_allclose


def _load_pose(api, path, device, *, prepare_ligands=False):
    pose, ctx = api.pose_stack_from_file(
        DATA / path,
        device=device,
        prepare_ligands=prepare_ligands,
        optimize_hydrogens=False,
        return_context=True,
    )
    return pose, ctx.parameter_database


def _with_csts(pose, device, *specs):
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintSet

    cs = ConstraintSet.create_empty(n_poses=1, device=device)
    for term, atoms, params in specs:
        cs = cs.add_constraints(
            term, np.array(atoms, np.int32), jnp.array(params, jnp.float32)
        )
    return pose.replace(constraint_set=cs)


def _constrained_ubq_jax(api, device):
    from tmol_jax.score.constraint import ConstraintEnergyTerm as T

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    t = (
        np.asarray(pose.coords[0, 1]) + np.array([0.5, -0.3, 0.2], np.float32)
    ).tolist()
    bp = [
        [5.0, 10.0, 0.5, 1.0],
        [1.0, 25.0, 0.5, 1.0],
        [1.0, 8.0, 40.0, 1.0],
        [1.0, 5.0, 0.5, 1.0],
    ]
    dihed = [[[0, 4, 0], [0, 4, 1], [0, 4, 2], [0, 5, 0]]]
    fb_p = [[*t, 2.0, 0.1], [*t, 2.0, 100.0]]
    return _with_csts(
        pose,
        device,
        (T.harmonic, [[[0, 0, 1], [0, 10, 1]]], [[8.0, 0.5]]),
        (T.harmonic_angle, [[[0, 1, 1], [0, 2, 1], [0, 3, 1]]], [[1.8, 0.2]]),
        (T.harmonic_coordinate, [[[0, 0, 1]]], [[0.2, *t, 0.5]]),
        (T.bounded, [[[0, 0, 1], [0, j, 1]] for j in (1, 5, 15, 30)], bp),
        (T.circularharmonic, dihed, [[1.0, 0.3, 0.1]]),
        (T.coordinate_flatbottom, [[[0, 2, 1]], [[0, 3, 1]]], fb_p),
    )


def _assert_eg_close(e_a, g_a, e_r, g_r, e_tol=(1e-5, 1e-4), g_tol=(1e-4, 5e-4)):
    _allclose(np.asarray(e_a), e_r, rtol=e_tol[0], atol=e_tol[1])
    _allclose(np.asarray(g_a), g_r, rtol=g_tol[0], atol=g_tol[1])


def _build_plan(sfxn, pose, *, use_fused=True):
    from tmol_jax.score.score_function import _build_whole_pose_plan

    if not use_fused:
        return _build_whole_pose_plan(pose, sfxn._setup(pose), None, None)
    from tmol_jax.score.terms import prepare_nonbonded

    fused = sfxn._fused_nonbonded_terms()
    state = prepare_nonbonded(pose, fused) if fused else None
    return _build_whole_pose_plan(pose, sfxn._setup(pose, omit=fused), state, None)


def _check_live_plan(
    sfxn, pose, coords, *, bit, has_bit=True, n_extra=0, use_fused=True, tols=None
):
    import jax

    plan = _build_plan(sfxn, pose, use_fused=use_fused)
    assert plan is not None
    _, _, mask, _, _, extra = plan
    assert bool(mask & bit) is has_bit
    assert (extra == ()) if n_extra == 0 else (len(extra) == n_extra)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    e_plan, g_plan = scorer.value_and_grad()(coords)

    def per_channel(x):
        return scorer(x, sum_terms=False, apply_weights=True).sum(axis=0)

    _, g_ref = jax.value_and_grad(lambda x: per_channel(x).sum())(coords)
    e_ref = np.asarray(per_channel(coords))
    kw = {"e_tol": tols, "g_tol": tols} if tols else {}
    _assert_eg_close(e_plan, g_plan, e_ref, np.asarray(g_ref), **kw)
    return scorer


def _perturbed_ubq(api, device, shifts, dtype):
    import jax
    import jax.numpy as jnp

    pose = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    coords = np.asarray(pose.coords, dtype=dtype).copy()
    off0 = int(pose.block_coord_offset[0, 0])
    origin = coords[0, off0 + 1].copy()
    for blk, shift in shifts:
        coords[0, int(pose.block_coord_offset[0, blk]) + 1] = origin + np.array(
            shift, dtype
        )
    jd = jnp.float64 if dtype is np.float64 else jnp.float32
    cj = jax.device_put(jnp.asarray(coords, dtype=jd), device=device)
    return pose, coords, cj, off0


def _cst_sfxn(api, param_db, device, *, cart_w=0.0):
    sfxn = api.ScoreFunction(param_db=param_db, device=device)
    if cart_w:
        sfxn.set_weight(api.ScoreType.cart_lengths, cart_w)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)
    return sfxn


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
    pose, db = (
        (_constrained_ubq_jax(api, device), default_database)
        if with_constraints
        else _load_pose(api, fixture_path, device, prepare_ligands=prepare_ligands)
    )
    sfxn = api.beta2016_score_function(param_db=db, device=device)
    if with_constraints:
        sfxn.set_weight(api.ScoreType.constraint, 1.0)
    _check_live_plan(sfxn, pose, pose.coords, bit=expected_bit)


@pytest.mark.jax_only
def test_jax_live_whole_pose_plan_custom_constraint_fallback(
    api, device, default_database
):
    import jax.numpy as jnp

    def custom_cst(atoms, params):
        return jnp.sum((atoms[:, 0] - atoms[:, 1]) ** 2, axis=-1) * params[:, 0]

    ubq = api.pose_stack_from_file(DATA / "pdb/1ubq.pdb", device=device)
    pose = _with_csts(ubq, device, (custom_cst, [[[0, 0, 1], [0, 1, 1]]], [[0.5]]))
    sfxn = api.beta2016_score_function(param_db=default_database, device=device)
    sfxn.set_weight(api.ScoreType.constraint, 1.0)
    _check_live_plan(
        sfxn, pose, pose.coords, bit=PLAN_CONSTRAINT, has_bit=False, n_extra=1
    )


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

    pose, db = _load_pose(api, fixture_path, device, prepare_ligands=prepare_ligands)
    if na_only:
        sfxn = api.ScoreFunction(param_db=db, device=device)
        sfxn.set_weight(api.ScoreType.na_torsion, 1.0)
        sfxn.set_weight(api.ScoreType.na_torsion_well, 1.0)
    else:
        sfxn = api.beta2016_score_function(param_db=db, device=device)
    bound = api.score.EnergyTensorPlan.from_pose(
        pose, scorer=sfxn, optimize_hydrogens=False
    ).bind(device=device, dtype=jnp.float32)
    inner = bound.scorer
    assert inner._has_plan is True and (inner._plan_term_mask & expected_bit)
    assert inner._extra_specs == []
    e_arch, g_arch = inner.eval_eager(
        pose.coords, needs_grad=True, sum_terms=True, apply_weights=True
    )
    live = sfxn.render_whole_pose_scoring_module(pose)
    e_live, g_live = live.value_and_grad()(pose.coords)
    _assert_eg_close(e_arch, g_arch, np.asarray(e_live), np.asarray(g_live))


@pytest.mark.jax_only
def test_jax_whole_pose_plan_bounded_fp64_cutoff_and_tail(
    api, device, default_database
):
    """Mixed WholePosePlan bounded constraints match JAX eager in fp64."""
    import jax
    from tmol_jax.score.constraint import ConstraintEnergyTerm as T

    if not jax.config.x64_enabled:
        pytest.skip("fp64 bounded parity test requires jax_enable_x64=True")
    shifts = ((1, [1.15, 0.0, 0.0]), (2, [2.5, 0.0, 0.0]))
    pose, _, cj, _ = _perturbed_ubq(api, device, shifts, np.float64)
    atoms = [[[0, 0, 1], [0, 1, 1]], [[0, 0, 1], [0, 2, 1]]]
    params = [[0.5, 1.0, 0.3, 2.0], [0.5, 1.0, 0.3, 1.2]]
    pose = _with_csts(pose, device, (T.bounded, atoms, params))
    sfxn = _cst_sfxn(api, default_database, device, cart_w=0.1)
    _check_live_plan(
        sfxn, pose, cj, bit=PLAN_CONSTRAINT, use_fused=False, tols=(1e-12, 1e-11)
    )


@pytest.mark.jax_only
@pytest.mark.parametrize("mixed", [False, True])
def test_jax_whole_pose_plan_grad_wrt_constraint_params(
    api, device, default_database, mixed
):
    """jax.grad differentiates summed scores w.r.t. traced constraint parameters."""
    import jax
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm as T, ConstraintSet

    pose, _, cj, _ = _perturbed_ubq(api, device, ((1, [1.15, 0.0, 0.0]),), np.float32)
    atoms = np.array([[[0, 0, 1], [0, 1, 1]]], np.int32)
    params = jax.device_put(jnp.array([[1.0, 0.3]], jnp.float32), device=device)
    sfxn = _cst_sfxn(api, default_database, device, cart_w=0.1 if mixed else 0.0)

    def _loss(p, *, sum_terms):
        cs = ConstraintSet.create_empty(n_poses=1, device=device).add_constraints(
            T.harmonic, atoms, p
        )
        scorer = sfxn.render_whole_pose_scoring_module(
            pose.replace(constraint_set=cs), sum_terms=sum_terms
        )
        return scorer(cj).sum()

    g_s, g_d = (
        jax.grad(lambda p, s=s: _loss(p, sum_terms=s))(params) for s in (True, False)
    )
    _allclose(np.asarray(g_s), np.asarray(g_d), rtol=1e-6, atol=1e-6)
    exp = np.array([[-3.333333, -1.6666665]], np.float32)
    _allclose(np.asarray(g_s), exp, rtol=1e-5, atol=1e-5)


@pytest.mark.jax_only
def test_jax_constraint_only_preserves_coordinate_hvp(api, device, default_database):
    """Constraint-only JAX scoring stays pure JAX and preserves coordinate HVPs."""
    import jax
    import jax.numpy as jnp
    from tmol_jax.score.constraint import ConstraintEnergyTerm as T

    pose, coords, cj, off0 = _perturbed_ubq(
        api, device, ((1, [1.15, 0.0, 0.0]),), np.float32
    )
    spec = (T.harmonic, [[[0, 0, 1], [0, 1, 1]]], [[1.0, 0.3]])
    pose = _with_csts(pose, device, spec)
    sfxn = _cst_sfxn(api, default_database, device)
    assert _build_plan(sfxn, pose, use_fused=False) is None

    scorer = sfxn.render_whole_pose_scoring_module(pose)
    tan = np.zeros_like(coords)
    tan[0, off0 + 1, 0] = 1.0
    tj = jax.device_put(jnp.asarray(tan, jnp.float32), device=device)
    h_s, h_d = (
        jax.jvp(jax.grad(lambda x, s=s: scorer(x, sum_terms=s).sum()), (cj,), (tj,))[1]
        for s in (True, False)
    )
    _allclose(np.asarray(h_s), np.asarray(h_d), rtol=1e-6, atol=1e-6)
    _allclose(float(h_s[0, off0 + 1, 0]), 22.22222046, rtol=1e-5, atol=1e-5)
