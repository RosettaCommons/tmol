"""Parametrized scoring, AD, cross-backend parity, and 1.1.0 scoring contracts."""

from __future__ import annotations

import attr
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.data import DATA

from .execution import both_backends
from .molecules import (
    BACKBONE_CASES,
    DISULFIDE_CASES,
    DOMAIN_CASES,
    DUNBRACK_CASES,
    HBOND_CASES,
    METAL_CASES,
    MolecularCase,
    NA_CASES,
)
from .score import single_term

BETA2016_CHANNELS = set(
    "fa_ljatr fa_ljrep fa_lk fa_elec hbond lk_ball_iso lk_ball lk_bridge lk_bridge_uncpl "
    "rama omega disulfide metal_coordination cart_lengths cart_angles cart_torsions "
    "cart_impropers cart_hxltorsions dunbrack_rot dunbrack_rotdev dunbrack_semirot ref "
    "gen_torsions na_torsion na_torsion_well".split()
)
PRESET_CASES = {
    **DOMAIN_CASES,
    "hydrogen_bonded_mixed": HBOND_CASES["mixed_batch"],
    "disulfide_mixed": DISULFIDE_CASES["mixed_batch"],
    "metal_site": METAL_CASES["zinc_site"],
    "cyclic_peptide": BACKBONE_CASES["cyclic"],
}
NONZERO = {
    "ligand": ("gen_torsions", 1e-3, False),
    "connected_noncanonical": ("gen_torsions", 1e-3, False),
    "mixed_batch": ("gen_torsions", 1e-3, False),
    "hydrogen_bonded_mixed": ("hbond", 1.0, True),
    "disulfide_mixed": ("disulfide", 1e-3, True),
    "metal_site": ("metal_coordination", 1e-4, True),
}
_DUN_TERMS = ("dunbrack_rot", "dunbrack_rotdev", "dunbrack_semirot")
_NA_TERMS = ("na_torsion", "na_torsion_well")
_METAL_TERMS = ("metal_coordination",)
_UBQ_PDB = str(DATA / "pdb/1ubq.pdb")


def _ubq_pose(backend, residue_end):
    return backend.api().pose_stack_from_file(
        _UBQ_PDB, device=backend.device, residue_start=0, residue_end=residue_end
    )


def _beta2016(backend, param_db=None):
    extra = {} if param_db is None else {"param_db": param_db}
    return backend.api().beta2016_score_function(device=backend.device, **extra)


def _assert_close_3e5(actual, expected):
    assert_allclose(actual, expected, rtol=3e-5, atol=3e-4)


def _assert_weighted(total, grad, weights, vals, grads, v_tol, g_tol=(3e-5, 3e-4)):
    assert_allclose(
        total, (weights[:, None] * vals).sum(axis=0), rtol=v_tol[0], atol=v_tol[1]
    )
    assert_allclose(
        grad, np.einsum("c,cpai->pai", weights, grads), rtol=g_tol[0], atol=g_tol[1]
    )


def _assert_all_finite(*arrays):
    assert all(np.isfinite(arr).all() for arr in arrays)


def _assert_pair_close(j_pair, t_pair, v_tol, g_tol):
    for actual, expected, (rtol, atol) in zip(
        j_pair, t_pair, (v_tol, g_tol), strict=True
    ):
        assert_allclose(
            np.asarray(actual), expected.detach().cpu().numpy(), rtol=rtol, atol=atol
        )


def test_stock_term_contract(backend):
    """Every registered term must expose the shared native lane order and metadata."""
    from tmol_core.scoring import channels

    api, is_torch = backend.api(), backend.framework == "torch"
    # The default Torch preset is shared across callers. Use a private scorer.
    score = api.ScoreFunction(
        api.ParameterDatabase.get_default(), device=backend.device
    )
    for lanes in channels.TERM_CHANNELS.values():
        score.set_weight(api.ScoreType[lanes[0]], 1.0)
    terms = {term._term_key: term for term in score.all_terms()}
    assert terms.keys() == channels.TERM_CLASSES.keys()
    if is_torch:
        assert set(channels.TERM_CLASSES.values()) <= set(api.score.__all__)
        for name in ("ljlk", "elec", "hbond", "lk_ball", "cartbonded", "genbonded"):
            term = terms[name]
            assert term.get_atom_unique_id_name("ALA", "CA") == "UNIQUE_ID:ALA:CA"
            assert term.get_atom_wildcard_id_name("CA") == "WILDCARD_ID:CA"
            assert term.get_atom_cross_id_name("CA") == "CROSS_ID:CA"
    for key, term in terms.items():
        assert type(term).__name__ == channels.TERM_CLASSES[key] and term._is_stock
        assert term._native is channels.NATIVE_SCORES.get(key)
        assert term.class_name() == channels.term_name(key)
        assert channels.TERM_KEY_BY_NAME[term.class_name()] == key
        assert (
            tuple(st.name for st in term.score_types()) == channels.TERM_CHANNELS[key]
        )
        assert term.takes_movable_blocks() == (key in channels.MOVABLE_BLOCK_TERMS)
        assert term in (
            score.one_body_terms()
            if channels.TERM_N_BODIES[key] == 1
            else score.two_body_terms()
        )
        if is_torch:
            creators = api.score.ScoreTermFactory.creator_map
            creator = creators[term.score_types()[0]]
            assert creator.score_types() == term.score_types()
            assert all(creators[st] is creator for st in term.score_types())
        spec = channels.NATIVE_SCORES.get(key)
        if spec is None:
            continue
        if is_torch:
            from tmol.score._energy_term import _score_bridge

            assert callable(_score_bridge("pose_" + key))
            assert callable(_score_bridge("rotamer_" + key))
        else:
            from tmol_jax.score._native import register

            assert register(term._target)
            if spec.family != "connection" and not spec.charged:
                assert register(term._target + "_precise")
            if spec.family == "lk_ball":
                assert register(term._target + "_weighted")
                assert register(term._target + "_weighted_precise")
            if spec.charged or spec.family in ("backbone_torsion", "dunbrack"):
                assert register(term._rotamer_target + "_precise")
            if spec.family == "connection":
                assert register(f"tmol_{key}_rotamer_topology")
            assert register(term._rotamer_target)


def test_score_configuration_changes():
    """Changing one weight keeps sibling channels and native order intact."""
    from tmol_core.backend import get_backend

    api = get_backend()
    score = api.ScoreFunction(api.ParameterDatabase.get_default())
    st = api.ScoreType
    score.set_weight(st.omega, 1.0)
    score.set_weight(st.rama, 2.0)
    assert score.all_score_types() == [st.rama, st.omega]
    (term,) = score.all_terms()
    score.set_weight(st.omega, 0.0)
    assert score.all_terms() == [term] and float(score.get_weight(st.rama)) == 2.0
    score.set_weight(st.rama, 0.0)
    assert score.all_score_types() == [] and score.two_body_terms() == []

    score.set_weight(st.fa_ljrep, 1.0)
    score.set_option("soft_rep", True)
    (ljlk,) = score.configured_terms()
    assert ljlk.soft_repulsive
    score.set_options({})
    assert not score.configured_terms()[0].soft_repulsive

    score.set_weight(st.ref, 1.0)
    (ref,) = score.one_body_terms()
    score.set_weight(st.rama, 1.0)
    assert score.one_body_terms() == [ref]
    ljlk_again, backbone = score.two_body_terms()
    assert ljlk_again is ljlk and backbone is not term
    assert score.all_terms() == [ljlk, backbone, ref]
    assert score.all_score_types() == [
        st[name] for name in ("fa_ljatr", "fa_ljrep", "fa_lk", "rama", "omega", "ref")
    ]
    assert score.get_sorted_terms([ref, backbone, ljlk]) == (
        score.all_terms(),
        score.all_score_types(),
    )
    score.set_weight(st.ref, 0.0)
    assert score.one_body_terms() == []
    assert score.all_terms() == score.two_body_terms() == [ljlk, backbone]


@pytest.mark.parametrize("name", sorted(PRESET_CASES))
def test_beta2016_all_channels_and_derivatives(backend, name):
    """Verify all 25 beta2016 channels, totals, jacrev grads, and finite-diff AD."""
    backend.molecule(PRESET_CASES[name], terms=())
    channels, weights = backend.use_beta2016()
    assert len(channels) == 25 and set(channels) == BETA2016_CHANNELS
    coords = backend.coords()
    values, gradients = backend.channel_values_and_gradients(coords)
    assert values.shape == (25, len(coords))
    _assert_all_finite(values, gradients)
    total, gradient = backend.value_and_grad(coords)
    _assert_weighted(
        total, gradient, weights, values, gradients, (3e-6, 3e-5), (3e-5, 3e-5)
    )
    backend.assert_directional_derivative(
        coords, gradients, seed=910, rtol=2e-3, atol=2e-3
    )
    if name in NONZERO:
        channel_name, thresh, check_all = NONZERO[name]
        abs_vals = np.abs(values[channels.index(channel_name)])
        assert np.all(abs_vals > thresh) if check_all else np.max(abs_vals) > thresh


@pytest.mark.parametrize(
    "family,case,terms",
    [
        ("backbone_variants", BACKBONE_CASES["variants"], ("rama", "omega")),
        ("disulfide_ll", DISULFIDE_CASES["ll"], ("disulfide",)),
        ("dunbrack_l", DUNBRACK_CASES["l_peptide"], _DUN_TERMS),
        ("dunbrack_d", DUNBRACK_CASES["d_peptide"], _DUN_TERMS),
        ("hbond_ligand", HBOND_CASES["ligand_pair"], ("hbond",)),
        ("hbond_mod_dna", HBOND_CASES["modified_dna"], ("hbond",)),
        ("metal_bridge", METAL_CASES["bridging_donor"], _METAL_TERMS),
        ("metal_cluster_bridge", METAL_CASES["cluster_bridge"], _METAL_TERMS),
        ("na_termini", NA_CASES["termini"], _NA_TERMS),
        ("na_mixed", NA_CASES["mixed_batch"], _NA_TERMS),
    ],
)
def test_specialized_term_families_and_ad(backend, family, case, terms):
    """Each score family evaluates finitely and matches finite-difference AD."""
    backend.molecule(case, terms=terms)
    coords = backend.coords()
    values, grads = backend.channel_values_and_gradients(coords)
    _assert_all_finite(values, grads)
    backend.assert_directional_derivative(coords, grads, seed=417, rtol=3e-3, atol=3e-3)


@pytest.mark.jax_only
def test_jax_na_torsion_reference(backend):
    """The differentiable reference accepts a JAX term's native arguments under jit."""
    import jax
    from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
    from tmol_core.scoring.na_torsion_reference import na_torsion_scores

    backend.molecule(NA_CASES["mixed_batch"], terms=_NA_TERMS)
    (term,) = backend.score_function.all_terms()
    state = term.setup_for_pose_stack(backend.pose)
    scalars = tuple(float(state.attributes[k]) for k in NA_SCALAR_ATTRIBUTE_FIELDS)

    def reference(coords, params):
        return na_torsion_scores(coords.reshape(-1, 3), *params, *scalars).sum()

    energy, grad = jax.jit(jax.value_and_grad(reference))(
        backend.pose.coords, state.parameters
    )
    values, native_grad = backend.value_and_grad(backend.coords())
    assert_allclose(energy, values.sum(), rtol=2e-5, atol=2e-3)
    assert_allclose(grad, native_grad, rtol=5e-4, atol=5e-2)


def test_constraint_angle_and_input_widths(backend):
    """The middle atom is the vertex. A collapsed arm has zero derivative."""
    api, mod = backend.api(), backend.module
    score = single_term(
        api, api.ParameterDatabase.get_default(), backend.device, "constraint"
    )
    (term,) = score.all_terms()
    xyz = np.array(
        [[[0, 1, 0], [0, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 0], [1, 0, 0]]],
        np.float32,
    )
    params = np.array([[np.pi / 2 - 0.25, 0.5], [0, 1]], np.float32)
    atoms = np.zeros((2, 3, 3), np.int32)
    atoms_t, params_t = backend.array(atoms), backend.array(params)
    if backend.framework == "torch":
        coords_t = mod.tensor(xyz, device=backend.device, requires_grad=True)
        value = term.harmonic_angle(atoms=coords_t, params=params_t).sum()
        (grad,) = mod.autograd.grad(value, coords_t)
    else:
        coords_t = backend.array(xyz)
        value, grad = mod.jit(
            mod.value_and_grad(
                lambda pos: term.harmonic_angle(xyz=pos, params=params_t).sum()
            )
        )(coords_t)
    assert_allclose(backend.numpy(value), 0.25, atol=1e-6)
    expected = np.zeros_like(xyz)
    expected[0] = [[-2, 0, 0], [2, 2, 0], [0, -2, 0]]
    assert_allclose(backend.numpy(grad), expected, atol=2e-6)
    cs = api.ConstraintSet.create_empty(device=backend.device)
    with pytest.raises(ValueError, match="required atoms"):
        cs.add_constraints(term.harmonic_angle, atoms_t[:, :2], params_t)
    with pytest.raises(ValueError, match="required parameters"):
        cs.add_constraints(term.harmonic_angle, atoms_t, params_t[:, :1])


def test_movable_blocks_soft_rep_reweight_and_constraints(backend):
    """Test movable_blocks parity, soft_rep, weight updates, constraints, and batching."""
    api = backend.api()
    pose = _ubq_pose(backend, 12)
    param_db = api.ParameterDatabase.get_default()

    def eval_whole(fn):
        return backend.numpy(fn.render_whole_pose_scoring_module(pose)(pose.coords))

    sfxn = _beta2016(backend, param_db)
    full_v, full_g = backend.score_and_grad(pose, sfxn)

    movable = np.zeros(pose.block_type_ind.shape, dtype=bool)
    movable[0, 3:7] = True
    masked = sfxn.render_whole_pose_scoring_module(
        pose, movable_blocks=backend.array(movable)
    )
    part_v, part_g = backend.scorer_value_and_grad(masked, pose.coords)
    assert_allclose(part_v, full_v, rtol=1e-4, atol=2e-3)
    bti, off, na = (
        backend.numpy(arr)
        for arr in (
            pose.block_type_ind,
            pose.block_coord_offset,
            pose.packed_block_types.n_atoms,
        )
    )
    for block_idx in range(3, 7):
        start = int(off[0, block_idx])
        stop = start + int(na[bti[0, block_idx]])
        assert_allclose(
            part_g[0, start:stop], full_g[0, start:stop], rtol=2e-4, atol=5e-3
        )

    sfxn.set_weight(api.ScoreType.fa_ljrep, 0.25)
    rew = eval_whole(sfxn)
    assert np.isfinite(rew).all() and not np.allclose(rew, full_v)

    if backend.framework == "jax":
        reweighted = masked.with_weights(sfxn)
        assert_allclose(
            backend.numpy(reweighted(pose.coords)), rew, rtol=1e-4, atol=2e-3
        )
        assert_allclose(
            backend.numpy(reweighted(pose.coords, sum_terms=False)).sum(axis=0),
            rew,
            rtol=1e-4,
            atol=2e-3,
        )

    soft = _beta2016(backend, param_db)
    soft.set_options({"soft_rep": True})
    _assert_all_finite(eval_whole(soft))

    restraint = single_term(api, param_db, backend.device, "constraint")
    (constraint_term,) = restraint.all_terms()
    cs = api.ConstraintSet.create_empty(
        pose.n_poses, device=pose.device
    ).add_constraints(
        constraint_term.harmonic,
        backend.array([[[0, 0, 0], [0, 1, 0]]], np.int32),
        backend.array([[2.5, 1.0]], np.float32),
    )
    combined = _beta2016(backend, param_db)
    combined.set_weight(api.ScoreType.constraint, 1.0)

    def check_restraint(target, **options):
        # Compare the restraint in isolation: CUDA can accumulate the other
        # terms' float32 gradients in a different order on each call.
        energy, grad = backend.score_and_grad(target, restraint, **options)
        total, total_grad = backend.score_and_grad(target, combined, **options)
        _assert_all_finite(total, total_grad)
        _assert_close_3e5(total, full_v + energy)
        _assert_close_3e5(total_grad, full_g + grad)
        return energy, grad

    cv, cg = check_restraint(pose.replace(constraint_set=cs))
    assert cv[0] > 0
    assert_array_equal(np.flatnonzero(cg[0].any(axis=1)), off[0, :2])
    if backend.framework == "jax":
        cv_kw, cg_kw = check_restraint(pose, constraint_set=cs)
        assert_allclose(cv_kw, cv, rtol=1e-6, atol=1e-6)
        assert_allclose(cg_kw, cg, rtol=1e-6, atol=1e-6)
    _assert_all_finite(
        backend.numpy(sfxn.render_block_pair_scoring_module(pose)(pose.coords))
    )
    batched = api.PoseStackBuilder.from_poses([pose, pose], device=pose.device)
    assert batched.n_poses == 2 and batched[0].n_poses == 1
    assert pose.to(backend.device).device == backend.device


@pytest.mark.parametrize(
    "weights",
    [
        dict(
            cart_lengths=0.25,
            cart_angles=-0.5,
            cart_torsions=1.5,
            cart_impropers=0.75,
            cart_hxltorsions=2.0,
        ),
        dict(dunbrack_rot=0.25, dunbrack_rotdev=-0.5, dunbrack_semirot=1.5),
    ],
    ids=["cartesian", "dunbrack"],
)
def test_bonded_channel_weights_and_gradients(backend, weights):
    """The fused reduction must apply each channel weight exactly once."""
    case = MolecularCase((), (("SER", "THR", "TYR"), ("ALA", "SER")), ((3,), (2,)))
    backend.molecule(case, terms=tuple(weights))
    score = backend.score_function
    channels = score.all_score_types()
    values, gradients = backend.channel_values_and_gradients(backend.coords())
    for channel in channels:
        score.set_weight(channel, weights[channel.name])
    weight_vec = np.array([weights[channel.name] for channel in channels])
    total, gradient = backend.score_and_grad(backend.pose, score)
    _assert_close_3e5(total, weight_vec @ values)
    _assert_close_3e5(gradient, np.einsum("c,cpai->pai", weight_vec, gradients))


def test_bonded_plan_without_neighbor_tables(backend):
    backend.molecule(
        DOMAIN_CASES["d_peptide"], terms=("cart_lengths", "dunbrack_rot", "rama", "ref")
    )
    pose, score = backend.pose, backend.score_function
    without_neighbors = attr.evolve(pose, inter_block_bondsep=None)
    actual = backend.score_and_grad(without_neighbors, score)
    expected = backend.score_and_grad(pose, score)
    if backend.requested_device != "mps":
        plan = backend.api().score.EnergyTensorPlan.from_pose(
            without_neighbors, scorer=score, optimize_hydrogens=False
        )
        bound = plan.bind(device=backend.device, dtype=pose.coords.dtype)
        _assert_close_3e5(backend.numpy(bound.scorer(pose.coords)), expected[0])
    for actual_arr, expected_arr in zip(actual, expected):
        _assert_close_3e5(actual_arr, expected_arr)


@pytest.mark.jax_only
def test_jax_fused_weights_across_reductions(backend):
    """Trace a weighted variant from a scorer initially rendered without weights."""
    api = backend.api()
    pose = api.pose_stack_from_file(_UBQ_PDB, residue_end=8)
    score = api.ScoreFunction()
    score.set_weight(api.ScoreType.fa_ljrep, 0.4)
    score.set_weight(api.ScoreType.fa_elec, 0.7)
    # The pair alone takes the independent fused path. Adding ref selects
    # the whole-pose plan, which has a different native weight order.
    for ref_weight in (0.0, 1.3):
        score.set_weight(api.ScoreType.ref, ref_weight)
        scorer = score.render_whole_pose_scoring_module(
            pose, sum_terms=False, apply_weights=False
        )
        values = np.asarray(scorer(pose.coords))
        weights = np.asarray(score.weights_tensor())
        weighted = backend.module.jit(
            lambda coords: scorer(coords, sum_terms=True, apply_weights=True)
        )
        _assert_close_3e5(np.asarray(weighted(pose.coords)), weights @ values)
        _assert_close_3e5(
            np.asarray(scorer(pose.coords, sum_terms=True)), values.sum(0)
        )


@pytest.mark.cross_backend
def test_cross_backend_torch_jax_scoring_and_grad_parity(pytestconfig):
    """Exact value & gradient parity between Torch and JAX when both are installed."""
    torch, t_mod, t_dev, jax, tj, j_dev = both_backends(
        pytestconfig.getoption("backend")
    )
    for rel in (
        "pdb/1ubq.pdb",
        "disulfide/6dmz_3_47_ld.cif",
        "metal_fixtures/zn_tetrahedral_3ks3.cif.zst",
        "pdb/cyclic_peptide_1jbl.pdb",
        "pdb/1bna.pdb",
    ):
        path = str(DATA / rel)
        # Independent hydrogen optimization can choose different rotamers.
        # Check the two input layouts, then score exactly the same coordinates.
        t_pose = t_mod.pose_stack_from_file(
            path, device=t_dev, optimize_hydrogens=False
        )
        t_x = t_pose.coords.detach().clone().requires_grad_(True)
        t_val = t_mod.beta2016_score_function(
            device=t_dev
        ).render_whole_pose_scoring_module(t_pose)(t_x)
        t_grad = torch.autograd.grad(t_val.sum(), t_x)[0]
        with jax.default_device(j_dev):
            j_pose = tj.pose_stack_from_file(path, optimize_hydrogens=False)
            coords = t_x.detach().cpu().numpy()
            assert_allclose(np.asarray(j_pose.coords), coords, rtol=1e-5, atol=1e-4)
            j_pair = (
                tj.beta2016_score_function()
                .render_whole_pose_scoring_module(j_pose)
                .value_and_grad()(jax.device_put(coords, j_dev))
            )
        _assert_pair_close(j_pair, (t_val, t_grad), (2e-4, 2e-2), (5e-3, 5e-2))


@pytest.mark.cross_backend
@pytest.mark.parametrize(
    "fixture",
    [
        "covalent_fixtures/nglycan_tree_1ax2.cif",
        "covalent_fixtures/oglycan_sia_1g1s.cif",
        "covalent_fixtures/lys_biotin_1bdo.cif",
        "covalent_fixtures/peptide_inhibitor_7zv5.cif",
        "atomworks_regressions/isopeptide_2rm9.cif.zst",
    ],
)
def test_cross_backend_conjugate_torsions(fixture, tmp_path, pytestconfig):
    """Check generic torsion energies and gradients after JAX loads a Torch bundle."""
    torch, tm, t_dev, jax, tj, j_dev = both_backends(pytestconfig.getoption("backend"))
    bundle = str(tmp_path / "conjugate.tmol")

    def prepare(api, device, **kwargs):
        pose, ctx = api.pose_stack_from_file(
            str(DATA / fixture),
            device=device,
            prepare_ligands=True,
            optimize_hydrogens=False,
            packer_seed=2701,
            return_context=True,
            **kwargs,
        )
        score = api.ScoreFunction(ctx.parameter_database, device=device)
        score.set_weight(api.ScoreType.gen_torsions, 1.0)
        return pose.coords, score.render_whole_pose_scoring_module(pose)

    # Independent conformer refinement can change the positions of missing atoms.
    xyz, torch_score = prepare(tm, t_dev, ligand_seed=2701, ligand_params_output=bundle)
    # Move off the planar minimum to exercise the restoring gradient.
    phase = torch.arange(xyz.numel(), device=t_dev, dtype=torch.float64)
    coords = xyz.double() + 0.1 * phase.sin().reshape_as(xyz)
    value = torch_score(coords.requires_grad_())
    (grad,) = torch.autograd.grad(value.sum(), coords)
    assert torch.isfinite(value).all() and torch.isfinite(grad).all()
    assert grad.abs().max() > 1e-5
    with jax.default_device(j_dev), jax.enable_x64():
        j_xyz, jax_score = prepare(tj, j_dev, ligand_params_files=[bundle])
        assert_allclose(np.asarray(j_xyz), xyz.cpu().numpy(), rtol=1e-5, atol=1e-4)
        j_value, j_grad = jax_score.value_and_grad()(
            jax.device_put(coords.detach().cpu().numpy(), j_dev)
        )
    assert_allclose(j_value, value.detach().cpu().numpy(), rtol=2e-5, atol=2e-5)
    assert_allclose(j_grad, grad.cpu().numpy(), rtol=2e-5, atol=2e-5)


def test_redteam_scoring_edges_and_live_weights(backend):
    """Cover single-term plans, float64 coords, zero-movable blocks, and live weight edits."""
    pose = _ubq_pose(backend, 8)
    subsets = (
        "lk_ball|hbond|cart_lengths|dunbrack_rot|rama|ref hbond|ref cart_lengths|"
        "cart_lengths rama|gen_torsions rama|fa_ljatr fa_elec|fa_ljrep fa_elec ref"
    ).split("|")
    for spec in subsets:
        backend.molecule(DOMAIN_CASES["mixed_batch"], terms=tuple(spec.split()))
        coords = backend.coords()
        score_fn = backend.score_function
        weights = np.array(
            [float(score_fn.get_weight(st)) for st in score_fn.all_score_types()]
        )
        vals, grads = backend.channel_values_and_gradients(coords)
        total, grad = backend.value_and_grad(coords)
        _assert_all_finite(vals, grads)
        _assert_weighted(total, grad, weights, vals, grads, (3e-5, 3e-4))

    sfxn = _beta2016(backend)
    frozen = backend.array(np.zeros(pose.block_type_ind.shape, dtype=bool))
    for restore in (False, True):
        values, grads = backend.score_and_grad(
            pose, sfxn, movable_blocks=frozen, include_frozen_energy=restore
        )
        assert np.isfinite(values).all() and np.all(grads == 0)

    sc = sfxn.render_whole_pose_scoring_module(pose)
    if backend.framework == "torch" or backend.module.config.x64_enabled:
        x64 = backend.array(backend.numpy(pose.coords), dtype=np.float64)
        v64, g64 = backend.scorer_value_and_grad(sc, x64)
        assert v64.dtype == np.float64 and g64.dtype == np.float64
        _assert_all_finite(v64, g64)

    if backend.framework == "torch":
        torch = backend.module

        def check_scale(factor):
            before = sc(pose.coords).detach().clone()
            with torch.no_grad():
                sc.weights.mul_(factor)
            after = sc(pose.coords).detach().clone()
            torch.testing.assert_close(after, factor * before, rtol=1e-4, atol=1e-2)

        check_scale(2.0)
        if backend.requested_device == "cuda":
            sc.enable_cuda_graphs(pose.coords, mode="forward")
            check_scale(0.5)
    else:
        e0 = np.asarray(sc(pose.coords))
        sfxn2 = _beta2016(backend)
        for st in sfxn2.all_score_types():
            sfxn2.set_weight(st, 2.0 * float(sfxn2.get_weight(st)))
        sc2 = sc.with_weights(sfxn2)
        assert_allclose(
            np.asarray(sc2(pose.coords)),
            2.0 * e0,
            rtol=1e-4,
            atol=1e-2,
        )
        sfxn_soft = _beta2016(backend)
        sfxn_soft.set_options({"soft_rep": True})
        sc_soft = sc.with_weights(sfxn_soft)
        _assert_all_finite(np.asarray(sc_soft(pose.coords)))


@pytest.mark.jax_only
def test_jax_compact_objective_keyword_bound_operands(backend):
    """Compact value/gradient must agree with the full scorer after a DOF change."""
    import jax
    import jax.numpy as jnp

    backend.molecule(DOMAIN_CASES["d_peptide"], terms=())
    backend.use_beta2016()
    pose, sfxn = backend.pose, backend.score_function
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    reference = pose.coords
    selected = jnp.array([0, 4, 9], jnp.int32)
    active = jnp.arange(pose.n_poses, dtype=jnp.int32)
    value, derivative = scorer.compact_objective(reference, selected, active)
    delta = reference.reshape(-1)[selected] + jnp.array(
        [0.01, -0.02, 0.03], dtype=reference.dtype
    )
    coords = reference.reshape(-1).at[selected].set(delta).reshape(reference.shape)
    expected_e, expected_g = scorer.value_and_grad()(coords)
    actual_e, actual_g = derivative(delta)
    jax.block_until_ready((actual_e, actual_g))
    assert_allclose(actual_e, expected_e, atol=5e-3)
    assert_allclose(value(delta), expected_e, atol=5e-3)
    assert_allclose(actual_g, expected_g.reshape(-1)[selected], atol=0.05)
