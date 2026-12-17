"""Sampler allocation bounds must be checked before count narrowing."""

import pytest
import numpy as np

from tmol_core.pack.samplers import _checked_sample_count

INT_MAX = np.iinfo(np.int32).max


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
    samples = [
        (
            backend.array(row, np.int32),
            backend.array(np.repeat(np.arange(len(row)), row), np.int32),
            {},
        )
        for row in ([2, 3, 4, 1, 1], [1, 0, 1, 1, 2])
    ]
    _check_task_sample_budget(task, samples)
    task.chi_sample_budget = (5, 5)
    with pytest.raises(ValueError, match="6 combined rotamers at pose 0 block 0"):
        _check_task_sample_budget(task, samples)
    task.chi_sample_budget = None
    _check_task_sample_budget(task, samples)
