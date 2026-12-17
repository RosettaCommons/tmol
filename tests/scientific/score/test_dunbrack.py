"""Dunbrack term isolation across lookup changes and missing library families."""

import attr
import numpy as np
import pandas
import pytest

from tmol_core.runtime import to_numpy
from .dunbrack import (
    changed_database,
    fresh_scoring_pose,
    select_libraries,
    ubiquitin,
    with_library,
)


def _evaluate(backend, module, pose, block_pairs):
    shape = (3, pose.n_poses)
    if block_pairs:
        shape += (pose.max_n_blocks, pose.max_n_blocks)
    weights = np.arange(1, np.prod(shape) + 1, dtype=np.float64).reshape(shape)
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        scores, gradient = backend.scorer_value_and_grad(
            module, coords, weights=backend.array(weights)
        )
    assert np.isfinite(scores).all() and np.isfinite(gradient).all()
    return scores, gradient


def _assert_same(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-10, strict=True, equal_nan=False
        )


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_empty_families_preserve_scores_and_gradients(
    default_database, ubq_pdb, api, backend, device, kind, block_pairs
):
    full = getattr(default_database.scoring, default_database._dunbrack_attribute)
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
    full = getattr(default_database.scoring, default_database._dunbrack_attribute)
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
    full = getattr(default_database.scoring, default_database._dunbrack_attribute)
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
