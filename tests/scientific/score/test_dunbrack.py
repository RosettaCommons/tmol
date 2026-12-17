"""Dunbrack term isolation across lookup changes and missing library families."""

import attr
import numpy as np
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
