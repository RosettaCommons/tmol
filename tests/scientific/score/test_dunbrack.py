"""Dunbrack scoring with custom libraries, reflected grids and missing wells."""

import attr
import numpy as np
import pandas
import pytest

from tmol_core.runtime import to_numpy
from .mirror import mirror_pair
from .dunbrack import (
    changed_database,
    fresh_scoring_pose,
    mirror_operations,
    private_database,
    select_libraries,
    ubiquitin,
    with_library,
)


def _evaluate(backend, module, pose, block_pairs, *, normalize=False):
    shape = (3, pose.n_poses)
    if block_pairs:
        shape += (pose.max_n_blocks, pose.max_n_blocks)
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        size = int(np.prod(shape))
        xp = backend.xp
        weights = (
            xp.linspace(0.5, 1.5, size, dtype=xp.float64)
            if normalize
            else xp.arange(1, size + 1, dtype=xp.float64)
        )
        scores, gradient = backend.scorer_value_and_grad(
            module, coords, weights=weights.reshape(shape)
        )
    assert scores.shape == shape
    assert scores.dtype == gradient.dtype == np.float64
    assert np.isfinite(scores).all() and np.isfinite(gradient).all()
    return scores, gradient


def _assert_same(actual, expected, *, atol=1e-10, rtol=0):
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=rtol, atol=atol, strict=True, equal_nan=False
        )


def test_same_chi_well_in_both_precisions(api, backend, device, default_database):
    # Rotate Ser chi1 through each boundary. Round the coordinates only once,
    # so both scorers see the same atoms on the same side of the boundary.
    angles = np.deg2rad(
        np.repeat([-120, 0, 120], 7) + np.tile(np.arange(-3, 4), 3) * 1e-6
    )
    pose = api.extended_pose_stack_from_sequences(["ASL"] * len(angles), device=device)
    ser = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
    indices = [
        int(pose.block_coord_offset[0, 1]) + ser.atom_to_idx[a]
        for a in ("N", "CA", "CB", "OG")
    ]
    coords = to_numpy(pose.coords).copy()
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    for xyz, angle in zip(coords, angles):
        xyz[indices] = (
            np.array(
                [[1, 0, 0], [0, 0, 0], [0, 0, 1], [np.cos(angle), np.sin(angle), 1]]
            )
            @ rotation
        )

    score = backend.term_renderer("dunbrack", default_database, pose)()
    with backend.double_precision():
        single = to_numpy(score(backend.array(coords, np.float32)))
        double = to_numpy(score(backend.array(coords, np.float64)))
    np.testing.assert_allclose(single, double, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_empty_families_preserve_scores_and_gradients(
    default_database, ubq_pdb, api, backend, device, kind, block_pairs
):
    full = default_database.scoring.dun
    selected = select_libraries(full, kind)
    reference = attr.evolve(full, dun_lookup=selected.dun_lookup)
    pose = ubiquitin(api, ubq_pdb, device)
    results = []
    for library in (reference, selected):
        database = with_library(default_database, library)
        render = backend.term_renderer(
            "dunbrack", database, pose, block_pairs=block_pairs
        )
        results.append(_evaluate(backend, render(), pose, block_pairs))
    _assert_same(*results)
    if kind == "empty":
        assert all(np.count_nonzero(value) == 0 for value in results[-1])
    else:
        assert np.count_nonzero(results[-1][0]) > 0


@pytest.mark.parametrize("change", ["remap", "remove"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_shared_types_preserve_each_rendered_scorer(
    change, reverse, block_pairs, ubq_pdb, default_database, api, backend, device
):
    poses = [ubiquitin(api, ubq_pdb, device, end) for end in (8, 5)]
    pose = fresh_scoring_pose(api.PoseStackBuilder.from_poses(poses, device=device))
    databases = [default_database, changed_database(default_database, change)]
    if reverse:
        databases.reverse()

    def renderer(database, target):
        return backend.term_renderer(
            "dunbrack", database, target, block_pairs=block_pairs
        )

    expected = []
    for database in databases:
        fresh = fresh_scoring_pose(pose)
        expected.append(
            _evaluate(backend, renderer(database, fresh)(), fresh, block_pairs)
        )
    for before, after in zip(*expected, strict=True):
        assert not np.allclose(before, after, rtol=1e-5, atol=1e-8)

    # Keep every module alive across repeated setup on the same palette.
    renderers = []
    modules = []
    for database in databases:
        render = renderer(database, pose)
        renderers.append(render)
        modules.append(render())
    modules.extend(render(refresh=True) for render in renderers)
    for module, reference in zip(modules, expected * 2, strict=True):
        _assert_same(_evaluate(backend, module, pose, block_pairs), reference)
    for render, reference in zip(renderers, expected, strict=True):
        _assert_same(_evaluate(backend, render(), pose, block_pairs), reference)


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
    database = select_libraries(full, "rotameric")
    row = database.dun_lookup[0]
    if defect.startswith("missing"):
        database = attr.evolve(
            database,
            dun_lookup=(attr.evolve(row, dun_table_name="MISSING_TABLE"),),
            rotameric_libraries=(
                () if defect == "missing_empty" else database.rotameric_libraries
            ),
        )
    elif defect.endswith("residue"):
        other = row
        if defect == "conflicting_residue":
            semi = select_libraries(full, "semirotameric")
            database = attr.evolve(
                database, semi_rotameric_libraries=semi.semi_rotameric_libraries
            )
            other = attr.evolve(row, dun_table_name=semi.dun_lookup[0].dun_table_name)
        database = attr.evolve(database, dun_lookup=(*database.dun_lookup, other))
    elif defect == "duplicate_table":
        database = attr.evolve(
            database, rotameric_libraries=database.rotameric_libraries * 2
        )
    else:
        other = attr.evolve(
            full.semi_rotameric_libraries[0],
            table_name=database.rotameric_libraries[0].table_name,
        )
        database = attr.evolve(database, semi_rotameric_libraries=(other,))

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("derived tensor preparation reached before lookup validation")

    monkeypatch.setattr(
        "tmol_core.scoring.dunbrack._library_nchi", unexpected_allocation
    )
    with pytest.raises(ValueError, match=message):
        backend.dunbrack_tables(with_library(default_database, database))


def test_reordered_aliases_keep_family_local_indices(default_database, backend):
    full = default_database.scoring.dun
    leu = select_libraries(full, "rotameric")
    phe = select_libraries(full, "semirotameric")
    rows = (
        attr.evolve(phe.dun_lookup[0], residue_name="PHE_ALIAS"),
        attr.evolve(leu.dun_lookup[0], residue_name="LEU_ALIAS"),
        attr.evolve(phe.dun_lookup[0], residue_name="PHE_ALIAS_2"),
    )
    database = attr.evolve(
        leu, dun_lookup=rows, semi_rotameric_libraries=phe.semi_rotameric_libraries
    )
    resolver = backend.dunbrack_tables(with_library(default_database, database))
    for name, values in (
        ("all_table_indices", [1, 0, 1]),
        ("rotameric_table_indices", [-1, 0, -1]),
        ("semirotameric_table_indices", [0, -1, 0]),
    ):
        actual = getattr(resolver, name)
        if isinstance(actual, dict):
            assert list(actual.items()) == [
                (row.residue_name, v) for row, v in zip(rows, values, strict=True)
            ]
            continue
        expected = pandas.DataFrame(
            {"dun_table_name": values},
            index=pandas.Index([r.residue_name for r in rows], name="residue_name"),
        )
        pandas.testing.assert_frame_equal(actual, expected)


def _replace_grids(database, *grids):
    library = database.scoring.dun
    replacements = {grid.table_name: grid for grid in grids}
    assert replacements.keys() <= {
        g.table_name for g in library.semi_rotameric_libraries
    }
    tables = tuple(
        replacements.get(grid.table_name, grid)
        for grid in library.semi_rotameric_libraries
    )
    return with_library(database, attr.evolve(library, semi_rotameric_libraries=tables))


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
    shifted = attr.evolve(
        data,
        backbone_dihedral_start=start + shift * data.backbone_dihedral_step,
        rotamer_probabilities=xp.roll(data.rotamer_probabilities, (-1, 2), (1, 2)),
        rotamer_means=xp.roll(data.rotamer_means, (-1, 2), (1, 2)),
        rotamer_stdvs=xp.roll(data.rotamer_stdvs, (-1, 2), (1, 2)),
        prob_sorted_rot_inds=xp.roll(data.prob_sorted_rot_inds, (-1, 2), (0, 1)),
    )
    grid = attr.evolve(
        phe_grid,
        rotameric_data=shifted,
        nonrotameric_chi_probabilities=xp.roll(
            phe_grid.nonrotameric_chi_probabilities, (-1, 2), (1, 2)
        ),
    )
    pose = ubiquitin(api, ubq_pdb, device)
    results = []
    for database in (default_database, _replace_grids(default_database, grid)):
        render = backend.term_renderer(
            "dunbrack", database, pose, block_pairs=block_pairs
        )
        results.append(_evaluate(backend, render(), pose, block_pairs, normalize=True))
    _assert_same(*results, atol=2e-4, rtol=2e-5)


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
    source, mirrored = reflected_grids
    starts = [*source.rotameric_data.backbone_dihedral_start, source.non_rot_chi_start]
    targets = [
        *mirrored.rotameric_data.backbone_dihedral_start,
        mirrored.non_rot_chi_start,
    ]
    steps = [*source.rotameric_data.backbone_dihedral_step, source.non_rot_chi_step]
    table = source.nonrotameric_chi_probabilities
    reflected = mirrored.nonrotameric_chi_probabilities
    assert table.device == reflected.device
    expected = to_numpy(table)
    for dim, (start, target, step) in enumerate(
        zip(starts, targets, steps, strict=True), 1
    ):
        origin = -(float(start) + float(target)) / float(step)
        indices = (
            origin - np.arange(table.shape[dim], dtype=np.float32)
        ) % table.shape[dim]
        np.testing.assert_allclose(
            indices, indices.round(), rtol=0, atol=1e-6, equal_nan=False
        )
        expected = np.take(expected, indices.round().astype(np.int64), axis=dim)
    np.testing.assert_allclose(
        expected, to_numpy(reflected), rtol=0, atol=0, strict=True, equal_nan=False
    )


@pytest.mark.parametrize("block_pairs", [False, True])
def test_non_aligned_grid_mirrors_score_and_coordinate_gradients(
    default_database, backend, block_pairs, reflected_grids
):
    database = _replace_grids(default_database.with_symmetric_gly(), *reflected_grids)
    left, right = mirror_pair(database, backend)
    render = backend.term_renderer("dunbrack", database, left, block_pairs=block_pairs)
    original = _evaluate(backend, render(), left, block_pairs, normalize=True)
    scores, grad = _evaluate(
        backend, render(target=right), right, block_pairs, normalize=True
    )
    _assert_same(original, (scores, -grad), atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize(
    "name,chis",
    [
        ("LYS", [60.0, 60.0, -60.0, 60.0]),
        ("ARG", [180.0, -60.0, 60.0, -60.0]),
    ],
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
    for block in range(3):
        names = {a.name: i for i, a in enumerate(left.block_type(0, block).atoms)}
        start = int(left.block_coord_offset[0, block])
        assert len(order) == int(right.block_coord_offset[0, block])
        order.extend(start + names[a.name] for a in right.block_type(0, block).atoms)
    right = right.replace(coords=-left.coords[:, backend.xp.asarray(order)])

    def evaluate(pose):
        module = backend.term_renderer(
            "dunbrack", default_database, pose, block_pairs=True
        )()
        with backend.double_precision():
            coords = backend.array(to_numpy(pose.coords), np.float64)
            energy, gradient = backend.scorer_value_and_grad(
                lambda x: module(x)[:, 0, 1, 1], coords
            )
        assert energy.dtype == gradient.dtype == np.float64
        assert np.isfinite(energy).all() and np.isfinite(gradient).all()
        return energy, gradient

    scores, grad = evaluate(left)
    reflected, mirrored_grad = evaluate(right)
    np.testing.assert_allclose(scores, reflected, rtol=1e-5, atol=1e-5, strict=True)
    np.testing.assert_allclose(
        grad[:, order], -mirrored_grad, rtol=1e-5, atol=1e-4, strict=True
    )


def _fields(view):
    return view if isinstance(view, dict) else attr.asdict(view, recurse=False)


def test_no_libraries_still_supports_explicit_chi_sampling(default_database, backend):
    empty = select_libraries(default_database.scoring.dun, "empty")
    resolver = backend.dunbrack_tables(with_library(default_database, empty))
    for view in (resolver.scoring_db, resolver.scoring_db_aux, resolver.sampling_db):
        fields = _fields(view)
        assert fields
        for name, array in fields.items():
            assert np.prod(array.shape) == 0, name

    def integer(values):
        return backend.array(values, np.int32)

    xp = backend.xp
    values = backend.array([[[-0.7, 0.3, 1.8]]], np.float32)
    counts, _, _, chi = backend.sample_dunbrack(
        resolver,
        xp.zeros((1, 3), dtype=xp.float32),
        integer([0]),
        integer([0]),
        xp.empty((0, 4), dtype=xp.int32),
        integer([[0, -1]]),
        integer([[0]]),
        values,
        integer([[3]]),
        xp.ones(1, dtype=xp.float32),
        integer([1]),
    )
    assert counts.tolist() == [3]
    backend.assert_close(chi[:, 0], values.flatten())


def test_duplicate_lookup_names_are_rejected(default_database, backend, device):
    dun = default_database.scoring.dun
    duplicate = attr.evolve(dun, dun_lookup=(*dun.dun_lookup, dun.dun_lookup[0]))
    database = with_library(default_database, duplicate)
    with pytest.raises(ValueError, match="lookup names must be unique"):
        if backend.framework == "torch":
            backend.term_classes().DunbrackEnergyTerm(database, device=device)
        else:
            backend.dunbrack_tables(database)


def _shifted_mean_scorer(backend, database, pose, block_pairs, shift, monkeypatch):
    # Shift a private copy of every spline coefficient. The shared resolver
    # must stay unchanged, including after this scorer is released.
    if backend.framework == "torch":
        from tmol.score import DunbrackEnergyTerm
        from tests.scientific.execution import prepare_torch_term

        term = DunbrackEnergyTerm(database, device=pose.device)
        index = list(term.global_params.scoring_db).index("rotameric_mean_tables")
        term.dunbrack_db[index] = term.dunbrack_db[index].double() + shift
        prepare_torch_term(term, pose)
        render = (
            term.render_block_pair_scoring_module
            if block_pairs
            else term.render_whole_pose_scoring_module
        )
        return render(pose)

    from tmol_jax.score import terms

    original = terms.device_dunbrack_tables
    shifted = False

    def shift_tables(tables, dtype, device):
        nonlocal shifted
        values = list(original(tables, dtype, device))
        index = list(tables.scoring_db).index("rotameric_mean_tables")
        values[index] = values[index] + shift
        shifted = True
        return tuple(values)

    with monkeypatch.context() as patch:
        patch.setattr(terms, "device_dunbrack_tables", shift_tables)
        scorer = backend.term_renderer(
            "dunbrack", database, pose, block_pairs=block_pairs
        )()
    assert shifted
    return scorer


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("turns", [-2, 1, 3])
def test_mean_full_turns_preserve_energies_and_gradients(
    default_database, ubq_pdb, api, backend, device, block_pairs, turns, monkeypatch
):
    pose = ubiquitin(api, ubq_pdb, device)
    with backend.double_precision():
        if backend.framework == "jax":
            pose = pose.replace(coords=pose.coords.astype(np.float64))
        original = backend.term_renderer(
            "dunbrack", default_database, pose, block_pairs=block_pairs
        )()
        shifted = _shifted_mean_scorer(
            backend, default_database, pose, block_pairs, turns * 2 * np.pi, monkeypatch
        )
        _assert_same(
            _evaluate(backend, shifted, pose, block_pairs, normalize=True),
            _evaluate(backend, original, pose, block_pairs, normalize=True),
            atol=1e-8,
            rtol=1e-8,
        )


def _well_indices(backend, database, subset):
    if backend.framework == "torch":
        from tmol.score.dunbrack._params import DunbrackParamResolver

        rot, _, all_chi = DunbrackParamResolver._create_rotind2tableinds(
            subset, backend.device
        )
        return rot, all_chi
    tables = backend.dunbrack_tables(
        with_library(database, attr.evolve(subset, dun_lookup=()))
    )
    return (
        backend.array(tables.scoring_db["rotameric_rotind2tableind"]),
        backend.array(tables.sampling_db["all_chi_rotind2tableind"]),
    )


def test_missing_well_lookup_preserves_mirrors_and_defined_rows(
    default_database, backend
):
    database = default_database.scoring.dun
    _, mirrors = mirror_operations(backend)
    for library in database.rotameric_libraries:
        data = library.rotameric_data
        mirrored = attr.evolve(
            mirrors._mirror_rotameric_library(library), table_name="mirror"
        )
        subset = attr.evolve(
            database,
            rotameric_libraries=(library, mirrored),
            semi_rotameric_libraries=(),
        )
        rot, all_chi = _well_indices(backend, default_database, subset)
        rows, nchi = data.rotamers.shape
        n = 3**nchi
        assert bool((rot >= 0).all())
        assert bool((rot < rows).all())
        backend.assert_close(rot[:n], backend.xp.flip(rot[n:], (0,)))
        backend.assert_close(rot, all_chi)
        strides = 3 ** np.arange(nchi - 1, -1, -1)

        def indices(wells):
            return backend.array(((wells - 1) * strides).sum(1), np.int32)

        count = data.nrotamers() if backend.framework == "torch" else rows
        backend.assert_close(
            rot[indices(to_numpy(data.rotamers))],
            backend.xp.arange(count, dtype=rot.dtype),
        )
        aliases = to_numpy(data.rotamer_alias)
        if aliases.size:
            source, target = np.split(aliases, 2, axis=1)
            backend.assert_close(rot[indices(source)], rot[indices(target)])


def test_rendered_scorer_survives_parameter_owner_expiry(
    ubq_pdb, api, backend, default_database, device
):
    import gc
    import weakref

    pose = fresh_scoring_pose(ubiquitin(api, ubq_pdb, device, 8))
    database = changed_database(default_database, "remap")
    owner_ref = weakref.ref(database.scoring.dun)
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term

        term = setup_torch_term("DunbrackEnergyTerm", database, pose)
        module = term.render_whole_pose_scoring_module(pose)
        resolver_ref = weakref.ref(term.global_params)
    else:
        module = backend.term_renderer("dunbrack", database, pose)()
    expected = _evaluate(backend, module, pose, False)
    if backend.framework == "torch":
        del term
    del database
    gc.collect()
    assert owner_ref() is None
    if backend.framework == "torch":
        assert resolver_ref() is None
    _assert_same(_evaluate(backend, module, pose, False), expected, atol=0)


def test_released_database_and_resolver_are_not_retained(default_database, backend):
    import gc
    import weakref

    library = private_database(default_database.scoring.dun, "cache_lifetime")
    owner_ref = weakref.ref(library)
    database = with_library(default_database, library)
    resolver = backend.dunbrack_tables(database)
    assert backend.dunbrack_tables(database) is resolver
    resolver_ref = weakref.ref(resolver)
    del database, library
    gc.collect()
    assert owner_ref() is None
    # Consumers can still use the compiled tables after owner expiry.
    means = _fields(resolver.sampling_db)["rotameric_mean_tables"]
    assert np.isfinite(to_numpy(means)).all()
    del resolver
    gc.collect()
    assert resolver_ref() is None


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
def test_lazy_sampler_matches_eager_tables(default_database, backend, kind):
    from tmol_core.scoring.dunbrack import prepare_dunbrack_tables

    library = select_libraries(default_database.scoring.dun, kind)
    if kind == "rotameric":
        row = library.rotameric_libraries[0]
        data = row.rotameric_data
        probs = to_numpy(data.rotamer_probabilities).copy()
        probs[0, 0, 0] = 0
        values = (
            backend.module.from_numpy(probs) if backend.framework == "torch" else probs
        )
        changed = attr.evolve(data, rotamer_probabilities=values)
        library = attr.evolve(
            library, rotameric_libraries=(attr.evolve(row, rotameric_data=changed),)
        )

    if backend.framework == "torch":
        from tmol.score.dunbrack._params import _fit_coefficients as fit, _host_record

        host = _host_record(library)
    else:
        from tmol_jax.score._native import fit_bspline_tables as fit

        host = library

    eager = prepare_dunbrack_tables(host, fit)
    resolver = backend.dunbrack_tables(with_library(default_database, library))
    scoring = _fields(resolver.scoring_db)
    sampling = _fields(resolver.sampling_db)
    if kind == "rotameric":
        # Applying a floor for log scores must not affect sampling probabilities.
        np.testing.assert_array_equal(
            to_numpy(sampling["rotameric_prob_tables"][0]),
            fit([probs[0]])[0],
            strict=True,
        )
    assert tuple(scoring) == tuple(eager.scoring_db)
    assert sampling.keys() == eager.sampling_db.keys()
    for name, expected in eager.sampling_db.items():
        if name in scoring:
            assert sampling[name] is scoring[name]
        np.testing.assert_array_equal(
            to_numpy(sampling[name]), expected, strict=True, err_msg=name
        )


def _periodic_coefficients(source):
    # At grid points the cardinal cubic spline convolves with (1, 4, 1)/6.
    # Invert that linear system independently along every periodic axis.
    expected = source.astype(np.float64)
    for axis, width in enumerate(source.shape):
        identity = np.eye(width)
        system = (4 * identity + np.roll(identity, 1, 0) + np.roll(identity, -1, 0)) / 6
        rows = np.moveaxis(expected, axis, 0)
        solved = np.linalg.solve(system, rows.reshape(width, -1)).reshape(rows.shape)
        expected = np.moveaxis(solved, 0, axis)
    return expected


@pytest.mark.parametrize(
    "shape", [(1, 2), (2, 3), (5, 8), (12, 18), (1, 2, 3), (3, 4, 5, 6)]
)
def test_periodic_coefficients_match_independent_linear_solve(backend, shape):
    # Both frontends fit their parameter tables on the host.
    if backend.framework == "torch":
        from tmol.numeric._bspline import BSplineInterpolation

        torch = backend.module
        source = torch.cos(
            torch.arange(int(np.prod(shape)), device="cpu", dtype=torch.float32)
        ).reshape(shape)
        actual = BSplineInterpolation.from_coordinates(source).coeffs
        assert actual.device == source.device
    else:
        from tmol_jax.score._native import fit_bspline_coefficients

        source = np.cos(np.arange(np.prod(shape), dtype=np.float32)).reshape(shape)
        actual = fit_bspline_coefficients(source)
    np.testing.assert_allclose(
        to_numpy(actual).astype(np.float64),
        _periodic_coefficients(to_numpy(source)),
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

        def single(table):
            return BSplineInterpolation._coefficients_from_coordinates(
                backend.module.from_numpy(table)
            ).numpy()

    else:
        from tmol_jax.score._native import (
            fit_bspline_coefficients as single,
            fit_bspline_tables as fit,
        )

    expected = [single(table) for table in tables]
    for table, actual, reference in zip(tables, fit(tables), expected, strict=True):
        np.testing.assert_array_equal(actual, reference, strict=True)
        np.testing.assert_allclose(
            actual, _periodic_coefficients(table), atol=2e-5, rtol=2e-6, equal_nan=False
        )
