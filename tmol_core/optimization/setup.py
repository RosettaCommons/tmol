"""Shared segmented optimizer configuration and persistent-state preparation.

Executors own array storage and objective binding. The common policy owns buffer
shapes, lazy initialization, legacy checkpoint migration and context fields.
Allocation hooks distinguish real, boolean and index storage; all hooks return
arrays so immutable executors and stable Torch storage use the same policy.
"""

from math import isfinite
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np

DEFAULT_REPULSIVE_RAMP = (0.02, 0.25, 0.55, 1.0)


def validated_repulsive_ramp(schedule) -> tuple[float, ...]:
    ramp = tuple(float(v) for v in schedule)
    if not ramp:
        raise ValueError("ramp_schedule must not be empty")
    if any(not isfinite(v) or not 0.0 < v <= 1.0 for v in ramp):
        raise ValueError("ramp values must be finite and in (0, 1]")
    if any(r < lv for lv, r in zip(ramp, ramp[1:])):
        raise ValueError("ramp_schedule must be nondecreasing")
    if ramp[-1] != 1.0:
        raise ValueError("ramp_schedule must end at full repulsive weight (1.0)")
    return ramp


def prepare_segments_host(ids, n_segments=None, *, dtype=np.int32):
    """Return flattened IDs, segment count, width and optional scatter indices.

    An explicit count preserves empty segments, including trailing frozen poses.
    Validate before narrowing JAX indices or allocating a count array.
    """
    flat = np.asarray(ids).reshape(-1)
    size = flat.size
    is_int = np.issubdtype(flat.dtype, np.integer)
    sorted_flat = is_int and (size <= 1 or not np.any(flat[1:] < flat[:-1]))
    if size:
        lo = flat[0] if sorted_flat else flat.min()
        if lo < 0:
            raise AssertionError("segment_ids must be non-negative")
        required = int(flat[-1] if sorted_flat else flat.max()) + 1
    else:
        required = 0
    explicit = n_segments is not None
    if not explicit:
        if not required or required > size:
            raise AssertionError("segment_ids must not skip a segment")
        n_segments = required
    elif not _is_int(n_segments) or n_segments < 1:
        raise ValueError("n_segments must be a positive integer")
    else:
        n_segments = int(n_segments)
        if required > n_segments:
            raise ValueError("segment_ids must be smaller than n_segments")

    max_index = int(np.iinfo(dtype).max)
    if n_segments - 1 > max_index:
        raise OverflowError("padded segment layout exceeds index capacity")

    flat = flat.astype(dtype, copy=False)
    if not is_int:
        sorted_flat = size <= 1 or not np.any(flat[1:] < flat[:-1])
    if n_segments == 1 and size:
        return flat, 1, size, None
    seg_range = np.arange(n_segments, dtype=dtype)
    if sorted_flat and size and size % n_segments == 0:
        rows = flat.reshape(n_segments, -1)
        if np.array_equal(rows[:, 0], seg_range) and np.array_equal(
            rows[:, -1], seg_range
        ):
            return flat, n_segments, rows.shape[1], None

    if sorted_flat:
        ends = np.searchsorted(flat, seg_range, side="right")
        counts = np.diff(ends, prepend=0)
        offsets = ends - counts
    else:
        counts = np.bincount(flat, minlength=n_segments)
        offsets = counts.cumsum() - counts
    if not explicit and not counts.all():
        raise AssertionError("segment_ids must not skip a segment")
    width = max(1, int(counts.max()))
    if n_segments * width - 1 > max_index:
        raise OverflowError("padded segment layout exceeds index capacity")

    # Rank within each segment, preserving the original element order.
    ranks = np.arange(size, dtype=dtype)
    if not sorted_flat:
        # Narrow sort keys allow NumPy's stable radix sort for small batches.
        keys = flat.astype(np.min_scalar_type(required - 1), copy=False)
        out = np.empty(size, dtype=dtype)
        out[np.argsort(keys, kind="stable")] = ranks
        ranks = out
    ranks += (np.arange(n_segments, dtype=np.int64) * width - offsets).astype(dtype)[
        flat
    ]
    return flat, n_segments, width, ranks


LBFGS_DEFAULTS = dict(
    lr=1,
    max_iter=200,
    rtol=None,
    atol=1e-2,
    gradtol=None,
    history_size=200,
    minstep=1e-12,
    verbose=False,
    fixed_iterations=False,
    patience=5,
    value_only_line_search=False,
)


_UNSET = object()
_MASK_KEYS = ("converged", "stalled", "needs_reset", "was_reset")
_GROUP_KEYS = (
    "max_iter",
    "lr",
    "rtol",
    "atol",
    "patience",
    "gradtol",
    "fixed_iterations",
)


def _is_int(value):
    return not isinstance(value, bool) and isinstance(value, Integral)


def _scalar_real(value):
    """Return a concrete Python float for real scalars and 0-D non-bool arrays."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Real):
        return float(value)
    if getattr(value, "ndim", None) != 0 or not callable(getattr(value, "item", None)):
        return None
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        name = getattr(dtype, "name", "") or str(dtype)
        kind = getattr(dtype, "kind", None)
        if kind is not None:
            if kind not in ("i", "u", "f") and name != "bfloat16":
                return None
        elif getattr(dtype, "is_complex", False) or name in ("bool", "torch.bool"):
            return None
    try:
        scalar = value.item()
    except Exception:
        return None
    if isinstance(scalar, bool) or (
        not isinstance(scalar, Real) and type(scalar).__name__ != "bfloat16"
    ):
        return None
    return float(scalar)


def validate_settings(group, value_only_line_search, *, minstep=_UNSET):
    for name in ("patience", "history_size"):
        if not _is_int(group[name]) or group[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not _is_int(group["max_iter"]) or group["max_iter"] < 0:
        raise ValueError("max_iter must be a non-negative integer")
    lr = _scalar_real(group["lr"])
    if lr is None or not isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number")
    for name in ("rtol", "atol", "gradtol"):
        value = group[name]
        if value is not None:
            scalar = _scalar_real(value)
            if scalar is None or not isfinite(scalar) or scalar < 0:
                raise ValueError(f"{name} must be None or a finite nonnegative number")
    minstep_val = _scalar_real(group.get("minstep") if minstep is _UNSET else minstep)
    if minstep_val is None or not isfinite(minstep_val) or minstep_val <= 0:
        raise ValueError("minstep must be a finite positive number")
    if not isinstance(value_only_line_search, bool):
        raise TypeError("value_only_line_search must be bool")


def warn_small_tolerances(group, threshold):
    for name in ("rtol", "atol"):
        value = group[name]
        if value is not None and 0 < value < threshold:
            print(f"  WARNING: {name} ({value}) is too low for dtype! ({threshold})")


def migrate_settings(group, dtype_tolerance):
    """Restore pre-patience checkpoint semantics without changing new defaults."""
    if "patience" not in group:
        group["patience"] = 1
        for name in ("rtol", "atol"):
            if group[name] is None:
                group[name] = dtype_tolerance


class SegmentedLBFGSSetup:
    # Only these fields round-trip between the step context and a checkpoint.
    _step_fields = (
        "d",
        "x_backup",
        "t",
        "prev_flat_grad",
        "prev_loss_vec",
        "old_dirs_mat",
        "old_stps_mat",
        "history_start",
        "history_count",
        "x_ref",
        "converged",
        "stalled",
        "needs_reset",
        "was_reset",
        "small_steps",
        "any_needs_reset",
        "any_was_reset",
        "any_inactive",
    )

    def _step_setup(self, closure):
        """Bind the objective and prepare persistent buffers for one step."""
        group = self._setup_group()
        warn_small_tolerances(group, self._dtype_tolerance())
        param = self._setup_parameter()

        # NOTE: LBFGS has only global state, but we register it as state for
        # the first param, because this helps with casting in load_state_dict
        state = self._setup_state(param)
        state.setdefault("func_evals", 0)
        state.setdefault("n_iter", 0)

        # evaluate initial f(x)
        orig_loss = closure()
        # The optimizer uses the per-segment tensor below for all line-search
        # and convergence decisions. Materializing a Python scalar here forces
        # a device synchronization and is only useful for verbose reporting.
        loss = self._total_loss(orig_loss) if self.verbose else None
        loss_vec = self._last_loss_vec
        state["func_evals"] += 1

        x, flat_grad = self._setup_vectors(param)

        # Only iterations after the first can contribute a curvature pair.
        capacity = min(
            group["history_size"], max(1, state["n_iter"] + group["max_iter"] - 1)
        )

        # Preallocate on first call. `d` and `x_backup` must have stable
        # tensor identity so linefn (defined once in step) can capture them.
        is_fresh = state.get("d") is None
        if is_fresh:
            hist_shape = (capacity, self._n_segments, self._segment_size)
            state["d"] = self._empty_like(x)
            state["x_backup"] = self._empty_like(x)
            if not self._segments_are_dense:
                state["grad_pad"] = self._allocate(hist_shape[1:], x, "real", zero=True)
            # Unwritten slots read as absent (all-zero), keeping two-loop shape fixed.
            state["old_dirs_mat"] = self._allocate(hist_shape, x, "real", zero=True)
            state["old_stps_mat"] = self._allocate(hist_shape, x, "real", zero=True)
            state["history_start"] = state["history_count"] = 0
            state["x_ref"] = self._clone(x)
            for key in _MASK_KEYS:
                state[key] = self._allocate((self._n_segments,), x, "bool", zero=True)
            state["small_steps"] = self._allocate(
                (self._n_segments,), x, "index", zero=True
            )
            state["any_was_reset"] = state["any_needs_reset"] = False
            state["any_inactive"] = False
        else:
            if capacity > state["old_dirs_mat"].shape[0]:
                # Unroll ring before appending empty slots for continued/restored runs.
                from tmol_core.runtime import backend_for_array

                backend = backend_for_array(x)
                start = state["history_start"]
                for key in ("old_dirs_mat", "old_stps_mat"):
                    rows = state[key]
                    extra = self._allocate(
                        (capacity - len(rows), *rows.shape[1:]), x, "real", zero=True
                    )
                    state[key] = backend.concatenate(
                        (rows[start:], rows[:start], extra)
                    )
                state["history_start"] = 0
            # State loading casts masks/counters to the parameter's floating dtype.
            if state.get("small_steps") is None:
                state["small_steps"] = self._allocate(
                    (self._n_segments,), x, "index", zero=True
                )
            else:
                state["small_steps"] = self._state_cast(state["small_steps"], "index")
            for key in _MASK_KEYS:
                state[key] = self._state_cast(state[key], "bool")
            state.setdefault("any_was_reset", True)
            state.setdefault("any_needs_reset", False)
            state.setdefault("any_inactive", True)
        return SimpleNamespace(
            **{name: state.get(name) for name in self._step_fields},
            **{name: group[name] for name in _GROUP_KEYS},
            history_size=state["old_dirs_mat"].shape[0],
            fresh_history=is_fresh,
            closure=closure,
            state=state,
            param=param,
            x=x,
            flat_grad=flat_grad,
            gtd_seg=None,
            orig_loss=orig_loss,
            loss=loss,
            loss_vec=loss_vec,
            ls_evals=0,
        )
