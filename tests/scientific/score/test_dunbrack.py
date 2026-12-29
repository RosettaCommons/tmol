"""Dunbrack scoring with custom libraries, reflected grids and missing wells."""

import gc
import weakref

import attr
from attr import evolve
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas
import pytest

from tmol_core.runtime import to_numpy
from . import dunbrack as dh
from .dunbrack import mirror_operations, select_libraries
from .mirror import mirror_pair

_DEFAULT = object()


def _render(backend, db, pose, block_pairs=_DEFAULT):
    kw = {} if block_pairs is _DEFAULT else {"block_pairs": block_pairs}
    return backend.term_renderer("dunbrack", db, pose, **kw)


def _evaluate(backend, module, pose, block_pairs, *, normalize=False):
    sh = (3, pose.n_poses) + ((pose.max_n_blocks,) * 2 if block_pairs else ())
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        n, xp = int(np.prod(sh)), backend.xp
        w = (
            xp.linspace(0.5, 1.5, n, dtype=xp.float64)
            if normalize
            else xp.arange(1, n + 1, dtype=xp.float64)
        )
        sc, grad = backend.scorer_value_and_grad(module, coords, weights=w.reshape(sh))
    assert sc.shape == sh and sc.dtype == grad.dtype == np.float64
    assert np.isfinite(sc).all() and np.isfinite(grad).all()
    return sc, grad


def _eval_db(backend, db, pose, block_pairs, **kw):
    return _evaluate(
        backend, _render(backend, db, pose, block_pairs)(), pose, block_pairs, **kw
    )


def _assert_same(actual, expected, *, atol=1e-10, rtol=0):
    for a, b in zip(actual, expected, strict=True):
        assert_allclose(a, b, rtol=rtol, atol=atol, strict=True, equal_nan=False)


def test_same_chi_well_in_both_precisions(api, backend, device, default_database):
    ang = np.deg2rad(np.repeat([-120, 0, 120], 7) + np.tile(np.arange(-3, 4), 3) * 1e-6)
    pose = api.extended_pose_stack_from_sequences(["ASL"] * len(ang), device=device)
    ser = pose.block_type(0, 1)
    idxs = [
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx[a]
        for a in ("N", "CA", "CB", "OG")
    ]
    coords, rot = (
        to_numpy(pose.coords).copy(),
        np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3,
    )
    for xyz, a in zip(coords, ang):
        xyz[idxs] = (
            np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1], [np.cos(a), np.sin(a), 1]]) @ rot
        )

    score = _render(backend, default_database, pose)()
    with backend.double_precision():
        s32 = to_numpy(score(backend.array(coords, np.float32)))
        s64 = to_numpy(score(backend.array(coords, np.float64)))
    assert_allclose(s32, s64, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_empty_families_preserve_scores_and_gradients(
    default_database, ubq_pdb, api, backend, device, kind, block_pairs
):
    full = default_database.scoring.dun
    sel = select_libraries(full, kind)
    ref = evolve(full, dun_lookup=sel.dun_lookup)
    pose = dh.ubiquitin(api, ubq_pdb, device)
    res = [
        _eval_db(backend, dh.with_library(default_database, lib), pose, block_pairs)
        for lib in (ref, sel)
    ]
    _assert_same(*res)
    if kind == "empty":
        assert all(np.count_nonzero(v) == 0 for v in res[-1])
    else:
        assert np.count_nonzero(res[-1][0]) > 0


@pytest.mark.parametrize("change", ["remap", "remove"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_shared_types_preserve_each_rendered_scorer(
    change, reverse, block_pairs, ubq_pdb, default_database, api, backend, device
):
    poses = [dh.ubiquitin(api, ubq_pdb, device, end) for end in (8, 5)]
    pose = dh.fresh_scoring_pose(api.PoseStackBuilder.from_poses(poses, device=device))
    dbs = [default_database, dh.changed_database(default_database, change)]
    if reverse:
        dbs.reverse()

    exp = [
        _eval_db(backend, db, dh.fresh_scoring_pose(pose), block_pairs) for db in dbs
    ]
    for before, after in zip(*exp, strict=True):
        assert not np.allclose(before, after, rtol=1e-5, atol=1e-8)

    rs, mods = [], []
    for db in dbs:
        r = _render(backend, db, pose, block_pairs)
        rs.append(r)
        mods.append(r())
    mods.extend(r(refresh=True) for r in rs)
    for mod, ref in zip(mods, exp * 2, strict=True):
        _assert_same(_evaluate(backend, mod, pose, block_pairs), ref)
    for r, ref in zip(rs, exp, strict=True):
        _assert_same(_evaluate(backend, r(), pose, block_pairs), ref)


@pytest.mark.parametrize(
    "defect, message",
    [
        ("missing", "MISSING_TABLE"),
        ("missing_empty", "MISSING_TABLE"),
        ("duplicate_residue", "lookup names must be unique"),
        ("conflicting_residue", "lookup names must be unique"),
        ("duplicate_table", "table names must be unique"),
        ("cross_family_table", "table names must be unique"),
    ],
)
def test_bad_lookup_is_rejected_before_tensor_preparation(
    default_database, backend, monkeypatch, defect, message
):
    full = default_database.scoring.dun
    db = select_libraries(full, "rotameric")
    row = db.dun_lookup[0]
    if defect.startswith("missing"):
        db = evolve(
            db,
            dun_lookup=(evolve(row, dun_table_name="MISSING_TABLE"),),
            rotameric_libraries=(
                () if defect == "missing_empty" else db.rotameric_libraries
            ),
        )
    elif defect.endswith("residue"):
        other = row
        if defect == "conflicting_residue":
            semi = select_libraries(full, "semirotameric")
            db = evolve(db, semi_rotameric_libraries=semi.semi_rotameric_libraries)
            other = evolve(row, dun_table_name=semi.dun_lookup[0].dun_table_name)
        db = evolve(db, dun_lookup=(*db.dun_lookup, other))
    elif defect == "duplicate_table":
        db = evolve(db, rotameric_libraries=db.rotameric_libraries * 2)
    else:
        other = evolve(
            full.semi_rotameric_libraries[0],
            table_name=db.rotameric_libraries[0].table_name,
        )
        db = evolve(db, semi_rotameric_libraries=(other,))

    def fail(*a, **kw):
        pytest.fail("derived tensor preparation reached before lookup validation")

    monkeypatch.setattr("tmol_core.scoring.dunbrack._library_nchi", fail)
    with pytest.raises(ValueError, match=message):
        backend.dunbrack_tables(dh.with_library(default_database, db))


def test_reordered_aliases_keep_family_local_indices(default_database, backend):
    full = default_database.scoring.dun
    leu, phe = select_libraries(full, "rotameric"), select_libraries(
        full, "semirotameric"
    )
    rows = (
        evolve(phe.dun_lookup[0], residue_name="PHE_ALIAS"),
        evolve(leu.dun_lookup[0], residue_name="LEU_ALIAS"),
        evolve(phe.dun_lookup[0], residue_name="PHE_ALIAS_2"),
    )
    db = evolve(
        leu, dun_lookup=rows, semi_rotameric_libraries=phe.semi_rotameric_libraries
    )
    res = backend.dunbrack_tables(dh.with_library(default_database, db))
    names = [r.residue_name for r in rows]
    for k, vals in (
        ("all_table_indices", [1, 0, 1]),
        ("rotameric_table_indices", [-1, 0, -1]),
        ("semirotameric_table_indices", [0, -1, 0]),
    ):
        act = getattr(res, k)
        if isinstance(act, dict):
            assert list(act.items()) == list(zip(names, vals, strict=True))
        else:
            exp = pandas.DataFrame(
                {"dun_table_name": vals}, index=pandas.Index(names, name="residue_name")
            )
            pandas.testing.assert_frame_equal(act, exp)


def _replace_grids(database, *grids):
    lib = database.scoring.dun
    repl = {g.table_name: g for g in grids}
    assert repl.keys() <= {g.table_name for g in lib.semi_rotameric_libraries}
    tables = tuple(repl.get(g.table_name, g) for g in lib.semi_rotameric_libraries)
    return dh.with_library(database, evolve(lib, semi_rotameric_libraries=tables))


@pytest.fixture
def phe_grid(default_database):
    library = select_libraries(default_database.scoring.dun, "semirotameric")
    (phe,) = library.semi_rotameric_libraries
    return phe


@pytest.mark.parametrize("block_pairs", [False, True])
def test_semirotameric_grid_reindexing_preserves_energies_and_gradients(
    default_database, ubq_pdb, api, backend, device, block_pairs, phe_grid
):
    # Circular reindexing with a matching origin shift defines the same potential.
    data = phe_grid.rotameric_data
    xp, _ = mirror_operations(backend)
    start = data.backbone_dihedral_start
    shift = xp.asarray([1, -2], dtype=start.dtype, device=start.device)

    def roll(a, ax=(1, 2)):
        return xp.roll(a, (-1, 2), ax)

    shifted = evolve(
        data,
        backbone_dihedral_start=start + shift * data.backbone_dihedral_step,
        rotamer_probabilities=roll(data.rotamer_probabilities),
        rotamer_means=roll(data.rotamer_means),
        rotamer_stdvs=roll(data.rotamer_stdvs),
        prob_sorted_rot_inds=roll(data.prob_sorted_rot_inds, (0, 1)),
    )
    grid = evolve(
        phe_grid,
        rotameric_data=shifted,
        nonrotameric_chi_probabilities=roll(phe_grid.nonrotameric_chi_probabilities),
    )
    pose = dh.ubiquitin(api, ubq_pdb, device)
    res = [
        _eval_db(backend, db, pose, block_pairs, normalize=True)
        for db in (default_database, _replace_grids(default_database, grid))
    ]
    _assert_same(*res, atol=2e-4, rtol=2e-5)


@pytest.fixture
def reflected_grids(phe_grid, backend):
    """Use a shifted origin and unequal strides on the three angular axes."""
    xp, ops = mirror_operations(backend)
    data = phe_grid.rotameric_data
    start, step = data.backbone_dihedral_start, data.backbone_dihedral_step
    source = attr.evolve(
        phe_grid,
        rotameric_data=attr.evolve(
            data,
            backbone_dihedral_start=start
            + xp.asarray([1.25, -2.0], dtype=start.dtype, device=start.device),
            backbone_dihedral_step=step
            * xp.asarray([2, 3], dtype=step.dtype, device=step.device),
            rotamer_probabilities=data.rotamer_probabilities[:, ::2, ::3],
            rotamer_means=data.rotamer_means[:, ::2, ::3],
            rotamer_stdvs=data.rotamer_stdvs[:, ::2, ::3],
            prob_sorted_rot_inds=data.prob_sorted_rot_inds[::2, ::3],
        ),
        non_rot_chi_start=phe_grid.non_rot_chi_start + 1.25,
        non_rot_chi_step=phe_grid.non_rot_chi_step * 2,
        nonrotameric_chi_probabilities=phe_grid.nonrotameric_chi_probabilities[
            :, ::2, ::3, ::2
        ],
    )
    return source, ops._mirror_semi_rotameric_library(source)


def test_reflected_grid_points_have_exact_reflected_coordinates(reflected_grids):
    src, mir = reflected_grids
    starts = [*src.rotameric_data.backbone_dihedral_start, src.non_rot_chi_start]
    targets = [*mir.rotameric_data.backbone_dihedral_start, mir.non_rot_chi_start]
    steps = [*src.rotameric_data.backbone_dihedral_step, src.non_rot_chi_step]
    tbl, refl = src.nonrotameric_chi_probabilities, mir.nonrotameric_chi_probabilities
    assert tbl.device == refl.device
    exp = to_numpy(tbl)
    for dim, (st, tgt, step) in enumerate(zip(starts, targets, steps, strict=True), 1):
        origin = -(float(st) + float(tgt)) / float(step)
        idxs = (origin - np.arange(tbl.shape[dim], dtype=np.float32)) % tbl.shape[dim]
        assert_allclose(idxs, idxs.round(), rtol=0, atol=1e-6, equal_nan=False)
        exp = np.take(exp, idxs.round().astype(np.int64), axis=dim)
    assert_allclose(exp, to_numpy(refl), rtol=0, atol=0, strict=True, equal_nan=False)


@pytest.mark.parametrize("block_pairs", [False, True])
def test_non_aligned_grid_mirrors_score_and_coordinate_gradients(
    default_database, backend, block_pairs, reflected_grids
):
    db = _replace_grids(default_database.with_symmetric_gly(), *reflected_grids)
    left, right = mirror_pair(db, backend)
    render = _render(backend, db, left, block_pairs)
    orig = _evaluate(backend, render(), left, block_pairs, normalize=True)
    scores, grad = _evaluate(
        backend, render(target=right), right, block_pairs, normalize=True
    )
    _assert_same(orig, (scores, -grad), atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize(
    "name,chis",
    [("LYS", [60.0, 60.0, -60.0, 60.0]), ("ARG", [180.0, -60.0, 60.0, -60.0])],
)
def test_missing_well_scores_and_gradients_mirror(
    api, backend, default_database, device, name, chis
):
    left = api.extended_pose_stack_from_sequences(f"AX[{name}]A", device=device)
    left = api.kinematics.set_named_torsions(
        left,
        [0] * 6,
        [1] * 6,
        ["phi", "psi", "chi1", "chi2", "chi3", "chi4"],
        [-60.0, -40.0, *chis],
    )
    right = api.extended_pose_stack_from_sequences(
        f"X[DALA]X[D{name}]X[DALA]", device=device
    )
    # The L and D residue types can store the same atoms in different orders.
    order = []
    for blk in range(3):
        names = {a.name: i for i, a in enumerate(left.block_type(0, blk).atoms)}
        st = int(left.block_coord_offset[0, blk])
        assert len(order) == int(right.block_coord_offset[0, blk])
        order.extend(st + names[a.name] for a in right.block_type(0, blk).atoms)
    right = right.replace(coords=-left.coords[:, backend.xp.asarray(order)])

    def eval_pose(pose):
        mod = _render(backend, default_database, pose, True)()
        with backend.double_precision():
            coords = backend.array(to_numpy(pose.coords), np.float64)
            e, g = backend.scorer_value_and_grad(lambda x: mod(x)[:, 0, 1, 1], coords)
        assert e.dtype == g.dtype == np.float64
        assert np.isfinite(e).all() and np.isfinite(g).all()
        return e, g

    scores, grad = eval_pose(left)
    refl, mir_grad = eval_pose(right)
    assert_allclose(scores, refl, rtol=1e-5, atol=1e-5, strict=True)
    assert_allclose(grad[:, order], -mir_grad, rtol=1e-5, atol=1e-4, strict=True)


def _fields(view):
    return view if isinstance(view, dict) else attr.asdict(view, recurse=False)


def test_no_libraries_still_supports_explicit_chi_sampling(default_database, backend):
    empty = select_libraries(default_database.scoring.dun, "empty")
    res = backend.dunbrack_tables(dh.with_library(default_database, empty))
    for view in (res.scoring_db, res.scoring_db_aux, res.sampling_db):
        fs = _fields(view)
        assert fs and all(np.prod(a.shape) == 0 for a in fs.values())

    def i32(v):
        return backend.array(v, np.int32)

    xp, vals = backend.xp, backend.array([[[-0.7, 0.3, 1.8]]], np.float32)
    counts, _, _, chi = backend.sample_dunbrack(
        res,
        xp.zeros((1, 3), dtype=xp.float32),
        i32([0]),
        i32([0]),
        xp.empty((0, 4), dtype=xp.int32),
        i32([[0, -1]]),
        i32([[0]]),
        vals,
        i32([[3]]),
        xp.ones(1, dtype=xp.float32),
        i32([1]),
    )
    assert counts.tolist() == [3]
    backend.assert_close(chi[:, 0], vals.flatten())


def test_duplicate_lookup_names_are_rejected(default_database, backend, device):
    dun = default_database.scoring.dun
    db = dh.with_library(
        default_database, evolve(dun, dun_lookup=(*dun.dun_lookup, dun.dun_lookup[0]))
    )
    with pytest.raises(ValueError, match="lookup names must be unique"):
        if backend.framework == "torch":
            backend.term_classes().DunbrackEnergyTerm(db, device=device)
        else:
            backend.dunbrack_tables(db)


def _shifted_mean_scorer(backend, db, pose, block_pairs, shift, monkeypatch):
    if backend.framework == "torch":
        from tmol.score import DunbrackEnergyTerm
        from tests.scientific.execution import prepare_torch_term

        term = DunbrackEnergyTerm(db, device=pose.device)
        i = list(term.global_params.scoring_db).index("rotameric_mean_tables")
        term.dunbrack_db[i] = term.dunbrack_db[i].double() + shift
        prepare_torch_term(term, pose)
        fn = (
            term.render_block_pair_scoring_module
            if block_pairs
            else term.render_whole_pose_scoring_module
        )
        return fn(pose)

    from tmol_jax.score import terms

    orig, hit = terms.device_dunbrack_tables, False

    def shift_tables(tables, dtype, device):
        nonlocal hit
        vals = list(orig(tables, dtype, device))
        i = list(tables.scoring_db).index("rotameric_mean_tables")
        vals[i], hit = vals[i] + shift, True
        return tuple(vals)

    with monkeypatch.context() as patch:
        patch.setattr(terms, "device_dunbrack_tables", shift_tables)
        sc = _render(backend, db, pose, block_pairs)()
    assert hit
    return sc


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("turns", [-2, 1, 3])
def test_mean_full_turns_preserve_energies_and_gradients(
    default_database, ubq_pdb, api, backend, device, block_pairs, turns, monkeypatch
):
    pose = dh.ubiquitin(api, ubq_pdb, device)
    with backend.double_precision():
        if backend.framework == "jax":
            pose = pose.replace(coords=pose.coords.astype(np.float64))
        orig = _render(backend, default_database, pose, block_pairs)()
        sh = _shifted_mean_scorer(
            backend, default_database, pose, block_pairs, turns * 2 * np.pi, monkeypatch
        )
        _assert_same(
            _evaluate(backend, sh, pose, block_pairs, normalize=True),
            _evaluate(backend, orig, pose, block_pairs, normalize=True),
            atol=1e-8,
            rtol=1e-8,
        )


def _well_indices(backend, db, subset):
    if backend.framework == "torch":
        from tmol.score.dunbrack._params import DunbrackParamResolver

        rot, _, all_chi = DunbrackParamResolver._create_rotind2tableinds(
            subset, backend.device
        )
        return rot, all_chi
    t = backend.dunbrack_tables(dh.with_library(db, evolve(subset, dun_lookup=())))
    return (
        backend.array(t.scoring_db["rotameric_rotind2tableind"]),
        backend.array(t.sampling_db["all_chi_rotind2tableind"]),
    )


def test_missing_well_lookup_preserves_mirrors_and_defined_rows(
    default_database, backend
):
    db, (_, mirrors) = default_database.scoring.dun, mirror_operations(backend)
    for lib in db.rotameric_libraries:
        data = lib.rotameric_data
        mir = evolve(mirrors._mirror_rotameric_library(lib), table_name="mirror")
        sub = evolve(db, rotameric_libraries=(lib, mir), semi_rotameric_libraries=())
        rot, all_chi = _well_indices(backend, default_database, sub)
        rows, nchi = data.rotamers.shape
        n = 3**nchi
        assert bool((rot >= 0).all()) and bool((rot < rows).all())
        backend.assert_close(rot[:n], backend.xp.flip(rot[n:], (0,)))
        backend.assert_close(rot, all_chi)
        st = 3 ** np.arange(nchi - 1, -1, -1)

        def idxs(w):
            return backend.array(((w - 1) * st).sum(1), np.int32)

        cnt = data.nrotamers() if backend.framework == "torch" else rows
        backend.assert_close(
            rot[idxs(to_numpy(data.rotamers))], backend.xp.arange(cnt, dtype=rot.dtype)
        )
        al = to_numpy(data.rotamer_alias)
        if al.size:
            s, t = np.split(al, 2, axis=1)
            backend.assert_close(rot[idxs(s)], rot[idxs(t)])


def test_rendered_scorer_survives_parameter_owner_expiry(
    ubq_pdb, api, backend, default_database, device
):
    pose = dh.fresh_scoring_pose(dh.ubiquitin(api, ubq_pdb, device, 8))
    db = dh.changed_database(default_database, "remap")
    owner_ref = weakref.ref(db.scoring.dun)
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term

        term = setup_torch_term("DunbrackEnergyTerm", db, pose)
        mod = term.render_whole_pose_scoring_module(pose)
        res_ref = weakref.ref(term.global_params)
    else:
        mod = _render(backend, db, pose)()
    exp = _evaluate(backend, mod, pose, False)
    if backend.framework == "torch":
        del term
    del db
    gc.collect()
    assert owner_ref() is None
    if backend.framework == "torch":
        assert res_ref() is None
    _assert_same(_evaluate(backend, mod, pose, False), exp, atol=0)


def test_released_database_and_resolver_are_not_retained(default_database, backend):
    lib = dh.private_database(default_database.scoring.dun, "cache_lifetime")
    owner_ref = weakref.ref(lib)
    db = dh.with_library(default_database, lib)
    res = backend.dunbrack_tables(db)
    assert backend.dunbrack_tables(db) is res
    res_ref = weakref.ref(res)
    del db, lib
    gc.collect()
    assert owner_ref() is None
    means = _fields(res.sampling_db)["rotameric_mean_tables"]
    assert np.isfinite(to_numpy(means)).all()
    del res
    gc.collect()
    assert res_ref() is None


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
def test_lazy_sampler_matches_eager_tables(default_database, backend, kind):
    from tmol_core.scoring.dunbrack import prepare_dunbrack_tables

    lib = select_libraries(default_database.scoring.dun, kind)
    if kind == "rotameric":
        row = lib.rotameric_libraries[0]
        probs = to_numpy(row.rotameric_data.rotamer_probabilities).copy()
        probs[0, 0, 0] = 0
        v = backend.module.from_numpy(probs) if backend.framework == "torch" else probs
        lib = evolve(
            lib,
            rotameric_libraries=(
                evolve(
                    row,
                    rotameric_data=evolve(row.rotameric_data, rotamer_probabilities=v),
                ),
            ),
        )

    if backend.framework == "torch":
        from tmol.score.dunbrack._params import _fit_coefficients as fit, _host_record

        host = _host_record(lib)
    else:
        from tmol_jax.score._native import fit_bspline_tables as fit

        host = lib

    eager = prepare_dunbrack_tables(host, fit)
    res = backend.dunbrack_tables(dh.with_library(default_database, lib))
    sc, sm = _fields(res.scoring_db), _fields(res.sampling_db)
    if kind == "rotameric":
        assert_array_equal(
            to_numpy(sm["rotameric_prob_tables"][0]), fit([probs[0]])[0], strict=True
        )
    assert (
        tuple(sc) == tuple(eager.scoring_db) and sm.keys() == eager.sampling_db.keys()
    )
    for nm, exp in eager.sampling_db.items():
        if nm in sc:
            assert sm[nm] is sc[nm]
        assert_array_equal(to_numpy(sm[nm]), exp, strict=True, err_msg=nm)


def _periodic_coefficients(source):
    exp = source.astype(np.float64)
    for ax, w in enumerate(source.shape):
        eye = np.eye(w)
        sys = (4 * eye + np.roll(eye, 1, 0) + np.roll(eye, -1, 0)) / 6
        rows = np.moveaxis(exp, ax, 0)
        exp = np.moveaxis(
            np.linalg.solve(sys, rows.reshape(w, -1)).reshape(rows.shape), 0, ax
        )
    return exp


@pytest.mark.parametrize(
    "shape", [(1, 2), (2, 3), (5, 8), (12, 18), (1, 2, 3), (3, 4, 5, 6)]
)
def test_periodic_coefficients_match_independent_linear_solve(backend, shape):
    if backend.framework == "torch":
        from tmol.numeric._bspline import BSplineInterpolation

        t = backend.module
        src = t.cos(
            t.arange(int(np.prod(shape)), device="cpu", dtype=t.float32)
        ).reshape(shape)
        act = BSplineInterpolation.from_coordinates(src).coeffs
        assert act.device == src.device
    else:
        from tmol_jax.score._native import fit_bspline_coefficients

        src = np.cos(np.arange(np.prod(shape), dtype=np.float32)).reshape(shape)
        act = fit_bspline_coefficients(src)
    assert_allclose(
        to_numpy(act).astype(np.float64),
        _periodic_coefficients(to_numpy(src)),
        atol=2e-5,
        rtol=2e-6,
        strict=True,
        equal_nan=False,
    )


@pytest.mark.parametrize("shape", [(5, 7), (3, 5, 7), (2, 3, 5, 7)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_batched_bspline_coefficients(backend, shape, dtype):
    rng = np.random.default_rng(42)
    tables = [
        rng.random(shape, dtype=dtype),
        rng.random(tuple(n + 1 for n in shape), dtype=dtype),
    ]
    if backend.framework == "torch":
        from tmol.numeric._bspline import BSplineInterpolation
        from tmol.score.dunbrack._params import _fit_coefficients as fit

        def single(tbl):
            return BSplineInterpolation._coefficients_from_coordinates(
                backend.module.from_numpy(tbl)
            ).numpy()

    else:
        from tmol_jax.score._native import (
            fit_bspline_coefficients as single,
            fit_bspline_tables as fit,
        )

    exp = [single(t) for t in tables]
    for tbl, act, ref in zip(tables, fit(tables), exp, strict=True):
        assert_array_equal(act, ref, strict=True)
        assert_allclose(
            act, _periodic_coefficients(tbl), atol=2e-5, rtol=2e-6, equal_nan=False
        )
