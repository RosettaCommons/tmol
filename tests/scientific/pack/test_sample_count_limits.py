"""Validate sampler budgets and ordered row merges before allocation."""

import attr
import numpy as np
import pytest

from tmol_core.pack.samplers import _checked_sample_count
from tmol_core.runtime import get_runtime

INT_MAX = np.iinfo(np.int32).max


@pytest.mark.parametrize("library_count,n_brt", [(2**31, 1), (2**30, 2)])
def test_public_sampler_rejects_possible_count_overflow(
    default_database, backend, library_count, n_brt
):
    resolver = backend.dunbrack_tables(default_database)
    sampling = resolver.sampling_db
    xp = backend.xp
    if backend.framework == "torch":
        counts = xp.full_like(sampling.n_rotamers_for_tableset, library_count)
        sampling = attr.evolve(sampling, n_rotamers_for_tableset=counts)
    else:
        counts = np.full_like(sampling["n_rotamers_for_tableset"], library_count)
        sampling = dict(sampling, n_rotamers_for_tableset=counts)
    resolver = attr.evolve(resolver, sampling_db=sampling)

    def zeros(shape, dtype=xp.int32):
        return xp.zeros(shape, dtype=dtype)

    # Possible-library counts must be checked before interpolation or allocation.
    with pytest.raises(backend.native_error, match="Dunbrack sampling count"):
        backend.sample_dunbrack(
            resolver,
            zeros((1, 3), xp.float32),
            zeros(n_brt),
            zeros(n_brt),
            zeros((0, 4)),
            backend.array([[i, 0] for i in range(n_brt)], np.int32),
            zeros((n_brt, 1)),
            zeros((n_brt, 1, 1), xp.float32),
            zeros((n_brt, 1)),
            xp.full((n_brt,), 0.98, dtype=xp.float32),
            xp.ones(n_brt, dtype=xp.int32),
        )


@pytest.mark.parametrize(
    "values",
    [
        [-1, 2],
        [INT_MAX + 1],
        [INT_MAX, 1],
        [2**62] * 4,  # an int64 sum can wrap back to zero
    ],
)
def test_invalid_sample_counts_cannot_size_allocations(values, backend):
    counts = backend.array(values, dtype=np.int64)
    with pytest.raises(ValueError, match="Sampling count"):
        _checked_sample_count(counts, 2**63, 2**63)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("values", [[], [0], [0, 2, 3], [INT_MAX - 1, 1]])
def test_valid_sample_count_boundaries(values, dtype, backend):
    counts = backend.array(values, dtype=dtype)
    assert _checked_sample_count(counts, INT_MAX, INT_MAX) == sum(values)


def test_per_type_budget_remains_separate_from_total(backend):
    counts = backend.array([3, 3])
    assert _checked_sample_count(counts, 2, 3) == 6
    with pytest.raises(ValueError, match="Sampling budget 2"):
        _checked_sample_count(counts, 2, 2)


def test_combined_limit_is_per_residue_and_pose(backend):
    from types import SimpleNamespace
    from tmol_core.pack.samplers import _check_task_sample_budget

    task = SimpleNamespace(
        chi_sample_budget=(4, 6),
        per_block_orig_block_type=np.zeros((2, 3)),
        cons_bt_pose=backend.array([0, 0, 0, 1, 1]),
        cons_bt_block=backend.array([0, 0, 2, 0, 0]),
    )
    samples = [_sample(backend, row) for row in ([2, 3, 4, 1, 1], [1, 0, 1, 1, 2])]
    _check_task_sample_budget(task, samples)
    task.chi_sample_budget = (5, 5)
    with pytest.raises(ValueError, match="6 combined rotamers at pose 0 block 0"):
        _check_task_sample_budget(task, samples)
    task.chi_sample_budget = None
    _check_task_sample_budget(task, samples)


def _sample(backend, row, dtype=np.int32):
    indices = np.repeat(np.arange(len(row)), row)
    return backend.array(row, np.int32), backend.array(indices, dtype), {}


@pytest.mark.parametrize(
    "counts",
    [
        [[2, 0, 1, 0], [0, 3, 2, 0], [1, 0, 0, 0]],
        [[0, 0], [0, 0]],
        [[], []],
        [[3, 1, 0, 2]],
        [[0, 0, 0], [2, 1, 3], [0, 0, 0]],
    ],
)
@pytest.mark.parametrize("mixed_indices", [False, True])
def test_merge_preserves_source_rows_and_empty_slots(counts, backend, mixed_indices):
    samples = [
        _sample(backend, row, np.int64 if mixed_indices and i == 0 else np.int32)
        for i, row in enumerate(counts)
    ]
    merged_counts, sampler_ids, gbts, masks, destinations = backend.merge_samples(
        samples
    )
    # Independent record enumeration, ordered by type, then sampler, then row.
    records = [
        (gbt, sampler, sum(counts[sampler][:gbt]) + local)
        for gbt in range(len(counts[0]))
        for sampler in range(len(counts))
        for local in range(counts[sampler][gbt])
    ]
    assert merged_counts.tolist() == [
        sum(row[g] for row in counts) for g in range(len(counts[0]))
    ]
    assert gbts.tolist() == [r[0] for r in records]
    assert sampler_ids.tolist() == [r[1] for r in records]
    for i, destination in enumerate(destinations):
        mask = sampler_ids == i
        assert mask.tolist() == [r[1] == i for r in records]
        if masks is not None:
            assert masks[i].tolist() == mask.tolist()
        assert destination.tolist() == [k for k, r in enumerate(records) if r[1] == i]
        # Distinct source row IDs check the inverse mapping on device.
        with backend.double_precision():
            payload = backend.array(np.full(len(records), -1, np.int64))
            rows = backend.array(np.arange(len(destination), dtype=np.int64))
            payload = get_runtime().scatter_set(payload, destination, rows)
            assert payload[mask].tolist() == [r[2] for r in records if r[1] == i]


@pytest.mark.parametrize(
    "counts, indices, dtype, match",
    [
        # counts that are not a plan at all
        ([-1, 2], [1], np.int32, "sample counts"),
        ([1, 2], [1], np.int32, "sample counts"),
        # a sum that would wrap int64 into an empty plan
        ([2**62] * 4, [], np.int64, "sample counts"),
        # source rows that do not match the ordered count intervals
        ([1, 1], [1, 0], np.int32, "source rows.*ordered sample counts"),
        ([2, 1], [0, 1, 1], np.int32, "source rows.*ordered sample counts"),
        ([1, 1], [-1, 1], np.int32, "source rows.*ordered sample counts"),
        ([1, 1], [0, 2], np.int32, "source rows.*ordered sample counts"),
        ([3, 2], [0, 1, 0, 1, 1], np.int32, "source rows.*ordered sample counts"),
    ],
)
def test_merge_rejects_a_plan_it_cannot_scatter(counts, indices, dtype, match, backend):
    """Every malformed plan is refused before anything is written."""
    sample = (backend.array(counts, dtype), backend.array(indices, np.int32), {})
    with pytest.raises(ValueError, match=match):
        backend.merge_samples([sample])
