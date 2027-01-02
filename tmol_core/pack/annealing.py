"""Trajectory metadata for the native annealers; no execution dependency."""

from operator import index

import numpy as np

DEFAULT_ANNEAL_TRAJECTORIES = 128
MIN_CPU_FUNNEL_THREADS = 8


def search_seed(seed):
    if not isinstance(seed, (int, np.integer)) or not -(1 << 63) <= int(seed) < 1 << 64:
        raise ValueError("search seed must be an integer in [-2**63, 2**64)")
    return int(seed) & ((1 << 64) - 1)


def cpu_seed_stream(seed):
    return np.random.RandomState(seed & 0xFFFFFFFF)


def next_cpu_seed(rng):
    """Draw the two MT19937 words used by the CPU packing schedule."""
    w0, w1 = rng.randint(0, 1 << 32, 2, dtype=np.uint64)
    return (int(w0) << 32) | int(w1)


def validate_anneal_trajectories(value):
    """Return an integer trajectory count accepted by the native int32 ABI."""
    value = index(value)
    if value < 4:
        raise ValueError(f"n_trajectories must be at least 4; got {value}")
    if value * 10 // 4 > 2**31 - 1:
        raise ValueError("annealer trajectory count exceeds int32")
    return value


def annealer_trajectory_counts(high=DEFAULT_ANNEAL_TRAJECTORIES, *, cpu=False):
    """Return high/low/final counts, preserving PR626 CPU/GPU rounding."""
    high = validate_anneal_trajectories(high)
    low = high * 10 // 4 if cpu else (high // 4) * 10
    return high, low, low // 4
