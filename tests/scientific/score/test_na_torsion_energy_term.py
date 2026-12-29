"""Native nucleotide torsion energies and derivatives against the array reference."""

import attr
import numpy as np
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy
from tmol_core.scoring.na_torsion import CHI, N_BASE_PER_POLYMER
from tmol_core.scoring.na_torsion_reference import (
    _wrap_degrees,
    na_torsion_scores,
    na_torsion_subterms,
    pucker_weights,
)
from . import pdb_pose, single_term, sugar_pucker_cycle

_eq = np.testing.assert_array_equal


@pytest.fixture
def score(api, default_database, device):
    return single_term(api, default_database, device, "na_torsion")


def _pose(backend, request, fixture):
    return pdb_pose(backend, request.getfixturevalue(fixture))


def _scorer(score, pose, per_block=False):
    name = (
        "render_block_pair_scoring_module"
        if per_block
        else "render_whole_pose_scoring_module"
    )
    return getattr(score, name)(pose).unweighted_scores


def _close(a, b, **kw):
    np.testing.assert_allclose(a, b, equal_nan=False, **kw)


@pytest.mark.parametrize("amplitude", [0.15, 0.35])
@pytest.mark.parametrize("temperature", [0.05, 0.001])
def test_pucker_slots_in_scoring_and_sampling(backend, amplitude, temperature):
    from tmol_core.pack.na_sampling import na_sampling_pucker

    xyz, exp = sugar_pucker_cycle(amplitude)
    rings = np.arange(xyz.size // 3).reshape(-1, 5)
    # At low temperature some rotations have numerically zero weight.
    with np.errstate(over="raise", invalid="raise"):
        _eq(na_sampling_pucker(xyz.reshape(-1, 3), rings, rings >= 0, temperature), exp)
    w = to_numpy(pucker_weights(backend.array(xyz, np.float32), temperature))
    np.testing.assert_allclose(w.sum(-1), 1, atol=2e-6)
    _eq(w.argmax(-1), exp)


@pytest.mark.parametrize(
    "fixture,names,n_scored",
    [
        ("dna_pdb", ("DA", "DC", "DG", "DT"), 24),  # 1BNA is 2 x 12 nt
        ("rna_pdb", ("RA", "RC", "RG", "RU"), 42),  # 3ZP8 chain A
    ],
)
def test_all_na_block_types_are_scoreable(
    fixture, names, n_scored, request, backend, score
):
    """Loss of P at the 5' terminus removes alpha and beta only."""
    p = _pose(backend, request, fixture)
    score.render_whole_pose_scoring_module(p)
    bases, _ = backend.na_torsion_inputs(score, p)
    bts = p.packed_block_types.active_block_types
    ok = {bt.name for bt, b in zip(bts, bases, strict=True) if b >= 0}
    sufs = ("", ":na5prime", ":na3prime", ":na5prime:na3prime")
    assert all(b + s in ok for b in names for s in sufs)
    t = to_numpy(p.block_type_ind)[0]
    assert (bases[t[t >= 0]] >= 0).sum() == n_scored


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_scores_na_and_ignores_protein(fixture, request, ubq_pdb, backend, score):
    def vals(pdb):
        p = pdb_pose(backend, pdb)
        return to_numpy(_scorer(score, p)(p.coords))

    na = vals(request.getfixturevalue(fixture))
    assert na.shape == (2, 1) and np.isfinite(na).all() and (na > 0).all()
    assert vals(ubq_pdb).sum() == 0.0


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3, 7])
def test_stacked_poses_scale_linearly(n_poses, fixture, request, backend, api, score):
    """The pose and block axes must stay separate when resolving atom indices."""
    p = _pose(backend, request, fixture)
    one = _scorer(score, p)(p.coords)
    batch = api.PoseStackBuilder.from_poses([p] * n_poses, device=backend.device)
    sc = _scorer(score, batch)(batch.coords)
    assert sc.shape == (2, n_poses)
    _close(to_numpy(sc), to_numpy(one).repeat(n_poses, axis=1), rtol=1e-5)


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3])
@pytest.mark.parametrize("per_block", [False, True])
def test_native_scores_and_gradients_match_reference(
    n_poses, fixture, per_block, request, backend, api, score
):
    """Use distinct upstream weights to check cross-block and cross-pose indexing."""
    one = _pose(backend, request, fixture)
    p = api.PoseStackBuilder.from_poses([one] * n_poses, device=backend.device)
    _assert_native_gradients(backend, score, p, per_block)


@pytest.mark.parametrize("per_block", [False, True])
@pytest.mark.parametrize(
    "settings", [{"pucker_temperature": 0.001}, {"bin_blend_sdev": 1.0}]
)
def test_narrow_bins_match_reference(
    dna_pdb, api, backend, default_database, settings, per_block
):
    ev, sc = attr.evolve, default_database.scoring
    na = sc.na_torsion
    gp = {k: ev(v, **settings) for k, v in na.global_parameters.items()}
    db = ev(default_database, scoring=ev(sc, na_torsion=ev(na, global_parameters=gp)))
    term = single_term(api, db, backend.device, "na_torsion")
    _assert_native_gradients(backend, term, pdb_pose(backend, dna_pdb), per_block)


def _assert_native_gradients(backend, score, pose, per_block):
    native = _scorer(score, pose, per_block)
    _, params = backend.na_torsion_inputs(score, pose)
    calc = backend.compile_reference(na_torsion_scores)

    def ref(x):
        v = calc(x.reshape(-1, 3), *params)
        return v if per_block else v.sum(-1)

    n, xp, dev = pose.max_n_blocks, backend.xp, backend.device
    sh = (2, pose.n_poses, n) if per_block else (2, pose.n_poses)
    w = xp.linspace(
        -1.2, 0.7, int(np.prod(sh)), device=dev, dtype=pose.coords.dtype
    ).reshape(sh)
    exp, ref_g = backend.scorer_value_and_grad(ref, pose.coords, weights=w)
    if per_block:
        w = w[..., None] * xp.eye(n, device=dev, dtype=w.dtype)
    act, grad = backend.scorer_value_and_grad(native, pose.coords, weights=w)
    if per_block:
        diag = np.diagonal(act, axis1=-2, axis2=-1)
        _close(act, diag[..., None] * np.eye(n), rtol=1.3e-6, atol=1e-5)
        act = diag
    _close(act, exp, rtol=2e-5, atol=2e-3)
    _close(grad, ref_g, rtol=5e-4, atol=5e-2)


def test_chi_gradient_across_zero(dna_pdb, backend, score):
    """Move the base through zero degrees without moving the sugar ring."""
    p = pdb_pose(backend, dna_pdb)
    native = _scorer(score, p)
    _, params = backend.na_torsion_inputs(score, p)
    _, _, indices, valid, *_ = params
    assert valid[0, 0, CHI]
    atoms = to_numpy(indices)[0, 0, CHI]
    xyz = to_numpy(p.coords).astype(np.float64)
    a, b, c, _ = xyz[0, atoms]
    xyz[0, atoms[3]] = c + (a - b)
    nrm = np.cross(c - b, a - b)
    d = np.zeros_like(xyz)
    d[0, atoms[3]] = nrm / np.linalg.norm(nrm)

    with backend.double_precision():
        x, dx = backend.array(xyz), backend.array(d)
        calc = backend.compile_reference(na_torsion_scores)

        def ref(coords):
            return calc(coords.reshape(-1, 3), *params).sum(-1)

        _close(to_numpy(native(x)), to_numpy(ref(x)), rtol=2e-5, atol=2e-3)
        # Check each score channel separately so errors cannot cancel.
        for fn in (native, ref):
            for ch in (0, 1):
                backend.gradcheck(
                    lambda s, f=fn, c=ch: f(x + s * dx)[c, 0],
                    0.0,
                    eps=1e-5,
                    atol=1e-4,
                    rtol=1e-4,
                )


@pytest.mark.parametrize("per_block", [False, True])
def test_native_degenerate_dihedral_has_finite_subgradient(
    dna_pdb, backend, score, per_block
):
    p = pdb_pose(backend, dna_pdb)
    sc = _scorer(score, p, per_block)
    _, (_, _, idx, val, *_) = backend.na_torsion_inputs(score, p)
    x = to_numpy(p.coords).copy()
    x.reshape(-1, 3)[to_numpy(idx)[to_numpy(val)][0]] = np.c_[
        np.arange(4), np.zeros((4, 2))
    ]
    vals, grad = backend.scorer_value_and_grad(sc, backend.array(x))
    assert np.isfinite(vals).all() and np.isfinite(grad).all()


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_subterms_sum_to_the_totals(fixture, request, backend, score):
    p = _pose(backend, request, fixture)
    tot = to_numpy(_scorer(score, p)(p.coords))
    _, params = backend.na_torsion_inputs(score, p)
    base, mask, *tbl, w_bb, w_chi, w_sug, temp, sdev = params
    bb, chi, sug, well = backend.compile_reference(na_torsion_subterms)(
        p.coords.reshape(-1, 3), base, mask, *tbl, temp, sdev
    )
    poly = to_numpy(base).clip(min=0) // N_BASE_PER_POLYMER
    harm = w_bb[poly] * bb + w_chi[poly] * chi + w_sug[poly] * sug
    m = to_numpy(mask)
    for r, comb in enumerate((harm, well)):
        _close(to_numpy(comb)[m].sum(), tot[r, 0], rtol=1e-5)
    assert all((to_numpy(s) > 0).any() for s in (bb, chi, sug, well))


def test_rotamer_energies_match_the_pose_energies(protein_dna_pdb, backend, api, score):
    """Include-current rotamers retain torsions reaching into neighboring blocks."""
    p = pdb_pose(backend, protein_dna_pdb)
    task = PackerTask(p, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(api.pack.IncludeCurrentSampler())
    st = SetPackerTask.from_packer_task(task)
    p, rots = api.pack.build_rotamers(p, st, p.packed_block_types.chem_db)
    mod = score.render_rotamer_scoring_module(p, rots)
    vals, (pi, i, j) = backend.sparse_scores(mod, rots.coords)
    pb = to_numpy(score.render_block_pair_scoring_module(p)(p.coords))
    ps, bs = to_numpy(rots.pose_for_rot), to_numpy(rots.block_ind_for_rot)
    per_rot, diag = np.zeros(len(ps), dtype=vals.dtype), (i == j) & (pi == ps[i])
    np.add.at(per_rot, i[diag], vals[diag])
    exp = pb[ps, bs, bs]
    dna = exp > 0
    assert dna.any()
    _close(per_rot[dna], exp[dna], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("delta", [-180.0, -179.9, 0.0, 179.9, 180.0, 360.0])
def test_wrap_degrees_range(backend, delta):
    assert -180.0 <= float(_wrap_degrees(backend.array(delta, np.float32))) < 180.0


def test_interaction_only_omits_diagonal_na_torsions(
    dna_pdb, backend, default_database, score
):
    p = pdb_pose(backend, dna_pdb)
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term
        from tmol.score.common._scoring_module import ZeroTermPoseScoringModule

        term = setup_torch_term("NaTorsionEnergyTerm", default_database, p)
        mod = term.render_block_pair_scoring_module(p, interaction_only=True)
        assert isinstance(mod, ZeroTermPoseScoringModule)
        vals = mod(p.coords)
    else:
        mod = score.render_block_pair_scoring_module(p, interaction_only=True)
        vals = mod.unweighted_scores(p.coords)
    assert vals.shape == (2, p.n_poses, p.max_n_blocks, p.max_n_blocks)
    assert not np.count_nonzero(to_numpy(vals))


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_gradcheck(fixture, request, backend, default_database):
    p = _pose(backend, request, fixture)
    mod = backend.term_renderer("na_torsion", default_database, p)()
    with backend.double_precision():
        x = backend.array(to_numpy(p.coords), np.float64)

        # High curvature requires a small step. Check all 120 components.
        def fn(h):
            return mod(backend.xp.concatenate((h, x[:, 40:]), axis=1)).sum()

        backend.gradcheck(fn, x[:, :40], eps=1e-6, atol=1e-4, rtol=1e-3)
