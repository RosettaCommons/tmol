"""JAX tensor modules, bound energy plans and dataset execution."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.io.tensor_plan import flat_chi_correction
from tmol_core.pack.tensor_opth import BaseTensorOptH, run_batch_opth, validate_seed
from tmol_core.scoring import tensor_energy as _te, tensor_leaf as _tl
from tmol_core.scoring.tensor_store import BaseEnergyTensorStore
from tmol_jax import _dlpack as _dl
from tmol_jax._ffi import resolve_device
from tmol_jax.pack import packing as _pk, rotamers as _rot
from tmol_jax.pack._native import correct_conformer_chi
from tmol_jax.pack._native import copy_conformer_rows  # noqa: F401 - compatibility
from tmol_jax.score import _tensor_export, _tensor_scorer as _scores


def _resolve_jax_score_dtype(dtype: Any = None) -> jnp.dtype:
    if dtype is None:
        return jnp.dtype(jnp.float64 if jax.config.x64_enabled else jnp.float32)
    dt = jnp.dtype(dtype)
    if dt not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        raise ValueError("dtype must be float32 or float64")
    if dt == jnp.dtype(jnp.float64) and not jax.config.x64_enabled:
        raise ValueError("float64 coordinates require jax_enable_x64=True")
    return dt


def _jax_to_numpy(val: Any) -> np.ndarray | None:
    if isinstance(val, (jax.Array, np.ndarray)):
        return np.asarray(val, order="C")
    return None


def _row_runs(
    dst_idx: np.ndarray, device: jax.Device, src: np.ndarray | None = None
) -> _rot._RowCopy | None:
    dst = np.asarray(dst_idx, dtype=np.int64).ravel()
    n = dst.size if src is None else src.size
    if n == 0:
        return None
    disc = np.diff(dst) != 1
    # Heavy and chi sources are contiguous. Only inspect their destinations.
    if src is not None:
        disc |= np.diff(src) != 1
    starts = np.r_[0, np.flatnonzero(disc) + 1]
    s = check_int32(starts if src is None else src[starts], "copy source exceeds int32")
    t = check_int32(dst[starts], "copy target exceeds int32")
    p = check_int32(np.r_[starts, n], "copy offset exceeds int32")
    return _rot._RowCopy(*jax.device_put((s, t, p), device), n)


class ScoringTensorParameters(_te.BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per JAX device."""

    _backend_name = "jax"
    _move, _to_numpy = staticmethod(jax.device_put), staticmethod(_jax_to_numpy)

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in (self._derived or self._tables).values())

    @staticmethod
    def _resolve_device(device):
        target = resolve_device(device)
        if target.platform not in ("cpu", "gpu"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        return target

    @staticmethod
    def _table(raw, device):
        if (table := _jax_to_numpy(raw)) is None:
            raise ValueError("Corrupt shared scoring tensor")
        return table

    @staticmethod
    def _read(path, max_bytes):
        if not _te.is_zstd_tensor_record(path):
            raise ValueError(
                f"Legacy PyTorch parameter archive {path.name} cannot be loaded in "
                "Torch-free JAX; seal or save parameters.bin instead"
            )
        return _te.read_record_numpy(path, max_bytes=max_bytes)[0]


def _place_context_frames_jax(coords, frames):
    return _tl.place_context_frames(coords, frames, jnp, in_place=False)


def _place_hydrogens_jax(coords, frames):
    pose, target, xyz = _tl.hydrogen_positions(coords, frames, jnp)
    return coords.at[pose, target].set(xyz)


def _place_metals_jax(coords, placements):
    centers, targets, disp = placements
    return coords.at[0, targets].set((coords[0, centers] + disp).astype(coords.dtype))


def _place_frames(fn, coords, frames, pullbacks):
    if not frames:
        return coords
    if pullbacks is None:
        return fn(coords, frames)
    placed, back = jax.vjp(lambda c: fn(c, frames), coords)
    pullbacks.append(lambda g: back(g)[0])
    return placed


def _place_leaves(coords, args, pullbacks):
    # Direct DLPack dispatch avoids tracing/compiling a VJP per ragged shape.
    def run(*cotangent):
        spec = jax.ShapeDtypeStruct(coords.shape, coords.dtype)
        attrs = {"operation": len(cotangent), "extent": 0, "width": 0}
        return _dl.dlpack_call_ffi(
            "tmol_leaf_atoms", (coords, *args, *cotangent), spec, attrs=attrs
        )

    if pullbacks is not None:
        pullbacks.append(run)
    return run()


def _coordinate_vjp(steps, gradient, source=None):
    for back in reversed(steps):
        gradient = back(gradient)
    return gradient if source is None else _dl.dlpack_gather_rows(gradient[0], source)


def _coordinate_call(fn, coords, source=None):
    """Expose the same eager pullbacks as batched scoring to standalone stages."""
    if not isinstance(coords, jax.core.Tracer):
        return fn(coords, None)

    def evaluate(x, steps):
        if isinstance(x, jax.core.Tracer):
            raise TypeError("Tensor modules require eager coordinates")
        return fn(x, steps)

    def forward(x):
        steps = []
        return evaluate(x, steps), tuple(jax.tree_util.Partial(b) for b in steps)

    apply = jax.custom_vjp(lambda x: evaluate(x, None))
    apply.defvjp(forward, lambda steps, g: (_coordinate_vjp(steps, g, source),))
    return apply(coords)


class _JaxLeafPlan:
    def __init__(self, leaf_state: dict[str, Any], device: jax.Device) -> None:
        self.device = device
        src_np = np.asarray(leaf_state["source"], dtype=np.int64)
        self.n_heavy = int(src_np.size)
        self.source = jax.device_put(
            check_int32(src_np, "heavy atom index exceeds int32"), device
        )
        raw_args = leaf_state["leaf_args"]

        def stage(arrays):
            # All integer leaf indices use the native int32 layout.
            raw = jax.tree.map(lambda a: _scores._convert_mode(a, "raw"), arrays)
            return jax.device_put(raw, device)

        self.leaf_args = stage(raw_args)
        nan_shape = (*np.asarray(raw_args[1]).shape, 3)
        self._nan_template = jax.device_put(
            np.full(nan_shape, np.nan, dtype=np.float32), device
        )
        self._heavy_copy = _row_runs(src_np, device)
        self.terminal_frames = tuple(leaf_state["terminal_frames"])
        self.hydrogen_frames = stage(leaf_state["hydrogen_frames"])
        self.metal_frames = leaf_state.get("metal_frames", ())
        if self.metal_frames:
            *indices, sites = self.metal_frames
            self.metal_frames = (*stage(indices), sites)
        steps = leaf_state.get("post_leaf_steps", ())
        self.post_leaf_steps = tuple(
            (k, stage(pl) if k == "icoor" else pl) for k, pl in steps
        )

    def __call__(
        self, heavy: jax.Array, pullbacks=None, *, _check_finite: bool = True
    ) -> jax.Array:
        bad = heavy.shape != (self.n_heavy, 3) or heavy.dtype != jnp.float32
        if bad or heavy.device != self.device:
            raise ValueError("Heavy coordinates differ from the prepared layout")
        coords = self._nan_template
        if self._heavy_copy is not None:
            coords = self._heavy_copy(coords[0], heavy)[None]
        coords = _place_frames(
            _place_context_frames_jax, coords, self.terminal_frames, pullbacks
        )
        coords = _place_leaves(coords, self.leaf_args, pullbacks)
        for kind, pl in self.post_leaf_steps:
            if kind == "icoor":
                coords = _place_leaves(coords, (*pl, *self.leaf_args[2:]), pullbacks)
            else:
                coords = _place_frames(_place_context_frames_jax, coords, pl, pullbacks)
        coords = _place_frames(
            _place_hydrogens_jax, coords, self.hydrogen_frames, pullbacks
        )
        if self.metal_frames:
            anchors, centers, targets, sites = self.metal_frames
            disp = _tl.metal_displacements_numpy(np.asarray(coords[0, anchors]), sites)
            with jax.enable_x64(True):
                pl = (centers, targets, jax.device_put(disp, self.device))
                coords = _place_frames(_place_metals_jax, coords, pl, pullbacks)
        if _check_finite and not _dl.dlpack_all_finite(coords.reshape(-1, 3)):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return coords


class _JaxOptHConformerPlan:
    def __init__(self, conf_state: dict[str, Any], device: jax.Device) -> None:
        self.device = device
        self.coordinate_shape = tuple(conf_state["coordinate_shape"])
        orig, forest = conf_state["original_forest"], conf_state["conformer_forest"]
        cids_np = forest[1:, 0]
        raw = (
            orig[0][1:],
            _rot._inverse_indices(orig),
            forest,
            cids_np,
            conf_state["nodes"],
            conf_state["scans"],
        )
        placed = jax.device_put(raw, device)
        self._orig_ids, self._inv_indices, self._forest, self._conformer_ids = placed[
            :4
        ]
        self._scan = (*placed[4:], conf_state["generations"])
        dof_src = conf_state["dof_source"]
        self.n_total = len(dof_src)
        self.dof_source = jax.device_put(check_int32(dof_src), device)
        chi_t = np.asarray(conf_state["chi_target"], np.int64)
        chi_col = np.ascontiguousarray(conf_state["chi_initial"], np.float32).reshape(
            -1, 1
        )
        self.chi_initial_col = jax.device_put(chi_col, device)
        self._chi_copy = _row_runs(chi_t * 9 + 3, device)
        sel, self._correction = conf_state["correction_valid"], None
        if sel.any():
            r2k = np.zeros(self.n_total, np.int32)
            r2k[cids_np] = np.arange(1, cids_np.size + 1)
            target = check_int32(conf_state["correction_target"][sel])
            z, seq = np.zeros(1, np.int32), np.arange(target.size, dtype=np.int32)
            atoms = r2k[conf_state["correction_atoms"][sel]]
            layout = flat_chi_correction(target, atoms, self.n_total, z, seq)
            intended = conf_state["chi_intended"][sel].astype(np.float32)[None]
            self._correction = jax.device_put((intended, layout), device)
        src, dst = conf_state["copy_source"], conf_state["copy_target"]
        self._row_copy = _row_runs(dst, device, np.asarray(src, np.int64).ravel())

    def build(self, coords: jax.Array) -> jax.Array:
        _te.validate_pose_coords(
            coords, self.coordinate_shape, self.device, jnp.float32
        )
        flat = coords.reshape(-1, 3)
        orig_dofs = _rot._eager_inverse(flat, self._orig_ids, self._inv_indices)
        dofs = _dl.dlpack_gather_rows(orig_dofs, self.dof_source, leading_zero=True)
        if self._chi_copy is not None:
            dofs = self._chi_copy(dofs.reshape(-1, 1), self.chi_initial_col)
            dofs = dofs.reshape(self.n_total + 1, 9)
        if self._correction is not None:
            chi, layout = self._correction
            dofs = correct_conformer_chi(
                dofs, chi, _rot._eager_forward(dofs, self._forest, self._scan), *layout
            )
        kto = _rot._eager_forward(dofs, self._forest, self._scan)
        res = _dl.dlpack_scatter_rows(
            kto, self._conformer_ids, self.n_total, src_offset=1
        )
        return res if self._row_copy is None else self._row_copy(res, flat)


class _JaxBoundOptH(BaseTensorOptH):
    _cat = staticmethod(jnp.concatenate)

    def __init__(self, pk_state, parameters):
        self.device = dev = parameters.device
        self.plat = "cuda" if dev.platform == "gpu" else dev.platform
        conf = pk_state["conformers"]
        self._prepare_topology(conf["rotamer_indices"], pk_state["topology"], self.plat)
        if self._has_molten_blocks:
            self.conformers = _JaxOptHConformerPlan(conf, dev)
            self.scorer = _scores._JaxRotamerScorer(
                pk_state["scoring"], parameters, self.conformers.n_total
            )

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.plat != "cuda" or not self._has_molten_blocks:
            return 0
        layout = _scores._array_bytes(self._ig, vars(self.conformers))
        return layout + self.scorer._local_gpu_bytes

    def _gather_chosen(
        self, rot_coords: jax.Array, top_assign_np: np.ndarray
    ) -> jax.Array:
        base, stride, slot = self._layout
        src = jax.device_put(base + stride * top_assign_np[slot], self.device)
        return _dl.dlpack_gather_rows(rot_coords, src)[None]

    def _anneal(self, graph, indices, values, seeds, trajectories):
        from tmol_jax.pack.graph import _annealing_arguments, _graph_from_entries

        layout, max_rots = graph
        args = _annealing_arguments(
            _graph_from_entries(layout, indices, values, self.chunk_size)
        )
        if self.plat == "cpu":
            rng = _pk._new_seed_stream(self.device, seeds[0])
            assign = _pk._anneal_cpu_assignments(
                args, self.chunk_size, rng, trajectories
            )
        else:
            # Draw once per distinct seed, keeping a row per pose for the CUDA RNG.
            rows = {s: _pk.cuda_phase_seeds(s & ((1 << 64) - 1), 0) for s in set(seeds)}
            phases = jax.device_put(np.stack([rows[s] for s in seeds]), self.device)
            kw = dict(
                phase_seeds=phases,
                chunk_size=self.chunk_size,
                max_rotamers=max_rots,
                n_trajectories=trajectories,
            )
            _, assign = _pk.anneal_cuda(*args, **kw)
        return np.asarray(assign[:, 0, :], np.int32)

    @staticmethod
    def _put_shifts(shifts, device):
        return jax.device_put(tuple(shifts), device)

    @classmethod
    def _ig_tensors(cls, rot, device):
        counts = rot["n_rots_for_block"]
        # The CUDA annealer sizes its work by retained rotamers per pose.
        max_rots = np.where(counts > 1, counts, 0).sum(axis=1).max()
        raw = tuple(check_int32(rot[k]) for k in cls._layout_fields)
        return jax.device_put(raw, device), int(max_rots)


class _BoundCoordinates(_te.BaseBoundCoordinates):
    _float_dtypes = (jnp.float32, jnp.float64)
    _tracers = (jax.core.Tracer,)
    _bind_leaf, _bind_opth = _JaxLeafPlan, _JaxBoundOptH

    def _make_hydrogen_mask(self, hydrogen):
        mask = np.zeros(self.coordinate_shape[:2], np.bool_)
        mask[0, hydrogen] = True
        return jax.device_put(mask, self._leaf.device)

    def complete(self, heavy_coords: jax.Array) -> jax.Array:
        heavy = self.heavy_coords(heavy_coords).astype(jnp.float32)
        return _coordinate_call(self._leaf, heavy, self.source_heavy_to_packed)

    def optimize_hydrogens(self, coords: jax.Array, seed: int = 0) -> jax.Array:
        seed = validate_seed(seed)

        def apply(x, steps):
            self._check_opth_layout(x)
            res = self._apply_opth(x, seed, steps)
            extra = () if res is x else (res.reshape(-1, 3),)
            if not _dl.dlpack_all_finite(x.reshape(-1, 3), *extra):
                raise ValueError("Nonfinite coordinates in tensor OptH")
            return res

        return _coordinate_call(apply, coords)

    def _rebuild_selected(self, coords, packed, pullbacks):
        a = self._leaf.leaf_args
        return _place_leaves(
            coords, (a[0], self._hydrogen_mask, *a[2:], packed), pullbacks
        )


class TensorModule(_te.BaseTensorModule):
    """Reusable leaf, OptH or scoring module with portable parameter tables."""

    _param_cls, _coordinates_cls = ScoringTensorParameters, _BoundCoordinates
    _export_opth = staticmethod(_tensor_export._export_opth_packing_numpy)
    _prepare_scorer = staticmethod(_tensor_export._export_sfxn_numpy)

    @staticmethod
    def _prepare_leaf(pose, source):
        def probe(coords, args):
            return np.asarray(
                _place_leaves(*jax.device_put((coords, args), pose.coords.device), None)
            )

        return _tl.prepare_tensor_leaf_plan_numpy(pose, source, run_leaf_probe=probe)

    @staticmethod
    def _bind_scorer(state, parameters, dtype=jnp.dtype(jnp.float32)):
        scorer = _scores._JaxWholePoseScorer(state, parameters, dtype)
        return scorer, scorer.coordinate_shape, scorer._local_gpu_bytes


render_leaf_atom_module = TensorModule.render_leaf_atom_module
render_opt_h_module = TensorModule.render_opt_h_module
render_scoring_module = TensorModule.render_scoring_module


class EnergyTensorPlan(_te.BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _module_cls, _param_cls = TensorModule, ScoringTensorParameters

    def to(self, device: jax.Device | str) -> EnergyTensorPlan:
        return type(self)(self._state, _default_device=resolve_device(device))

    @classmethod
    def _load_plan(
        cls,
        root: str | Path,
        spec: dict[str, Any] | None = None,
        runtime_id: str | None = None,
        max_bytes: int = 256 * 2**20,
        *,
        device: jax.Device | None = None,
    ) -> EnergyTensorPlan:
        state, _ = _te.read_record_numpy(Path(root), spec=spec, max_bytes=max_bytes)
        cls._verify_header(state, runtime_id)
        return cls(state, _default_device=resolve_device(device))

    def bind(
        self,
        parameters: ScoringTensorParameters | None = None,
        *,
        dtype: Any = None,
        device: jax.Device | str | None = None,
    ) -> BoundEnergyTensors:
        """Bind once for eager scoring, using float64 if x64 is enabled and float32 otherwise."""
        # A first lookup can occur inside a trace. Only coordinates depend on
        # that trace; cached plans and shared tables must outlive it.
        with jax.ensure_compile_time_eval():
            params = self._parameters(parameters, device)
            # The decoded record stays on the host. Count the arrays retained
            # by each stage on the device; the store applies its record-size floor.
            gpu_bytes = 0 if params.device.platform == "gpu" else None
            dt = _resolve_jax_score_dtype(dtype)
            bound = self._bind(BoundEnergyTensors, params, dt, gpu_bytes)
            if gpu_bytes is not None:
                bound._gpu_bytes += _scores._array_bytes(vars(bound._leaf))
            return bound


class BoundEnergyTensors(_BoundCoordinates):
    """Callable fixed-topology completion, OptH and differentiable scorer."""

    def fork(self) -> BoundEnergyTensors:
        """Share immutable arrays while keeping the caller's plan attributes local."""
        return copy(self)

    def _score_completed(
        self,
        heavy: jax.Array,
        completed: jax.Array,
        *,
        pullbacks,
        sum_terms: bool,
        apply_weights: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        if self._score_dtype == jnp.dtype(jnp.float64) and not jax.config.x64_enabled:
            raise ValueError("float64 scoring requires jax_enable_x64=True")
        live, hc = completed.astype(self._score_dtype), self._leaf._heavy_copy
        restore = (
            hc is not None and live.dtype == jnp.float64 and heavy.dtype == jnp.float64
        )
        if restore:
            live = hc(live[0], heavy)[None]
        e, g_full = self.scorer.eval_eager(
            live,
            needs_grad=pullbacks is not None,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )
        if g_full is None:
            return e, None
        # Preserve the direct float64 path exactly once. Only generated rows
        # contribute to the float32 reconstruction when heavy rows were replaced.
        source, g = self.source_heavy_to_packed, g_full.astype(jnp.float32)
        if restore:
            g = hc(g[0], jnp.zeros_like(heavy, dtype=g.dtype))[None]
        g_heavy = _coordinate_vjp(pullbacks, g, source)
        if restore:
            g_heavy = g_heavy + _dl.dlpack_gather_rows(g_full[0], source)
        return e, g_heavy

    def score(
        self,
        heavy_coords: jax.Array,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> jax.Array:
        """Score float32 or float64 heavy coordinates [n_heavy, 3] in angstroms.

        Returns [1] with coordinate gradients for the total score. Use
        ``sum_terms=False`` for [n_score_types, 1] diagnostics without gradients.
        """
        heavies, seeds = (self.heavy_coords(heavy_coords),), (validate_seed(seed),)
        return _score_heavies((self,), heavies, seeds, sum_terms, apply_weights)

    __call__ = score


class EnergyTensorStore(BaseEnergyTensorStore):
    """Dataset-scale precompiled energy store with JAX device LRU and async prefetch."""

    _split_heavy = staticmethod(lambda x, sizes: jnp.split(x, np.cumsum(sizes[:-1])))
    _plan_cls, _param_cls = EnergyTensorPlan, ScoringTensorParameters
    _resolve_score_dtype = staticmethod(_resolve_jax_score_dtype)

    def _is_gpu_device(self) -> bool:
        return self.device.platform == "gpu"

    def _evaluate_batch(
        self, keys, bounds, heavies, seeds, *, sum_terms, apply_weights
    ):
        return _score_heavies(
            bounds, tuple(heavies), seeds, sum_terms, apply_weights, self._pack_batch
        )


def _score_heavies(bounds, heavies, seeds, sum_terms, apply_weights, pack_batch=None):
    """One eager forward and VJP for a bound pose or a ragged store batch."""

    def evaluate(xs, needs_grad):
        if any(isinstance(h, jax.core.Tracer) for h in xs):
            raise TypeError(
                "Tensor scoring requires eager coordinates "
                "(use jax.grad or jax.value_and_grad without jax.jit)"
            )
        if not _dl.dlpack_all_finite(*xs):
            raise ValueError("Nonfinite coordinates in tensor score")
        pullbacks = [[] if needs_grad else None for _ in xs]
        completed = [
            b._leaf(h.astype(jnp.float32), s, _check_finite=False)
            for b, h, s in zip(bounds, xs, pullbacks, strict=True)
        ]
        run_batch_opth(bounds, completed, seeds, pack_batch, pullbacks=pullbacks)
        energies, gradients = [], []
        opts = dict(sum_terms=sum_terms, apply_weights=apply_weights)
        for b, h, comp, steps in zip(bounds, xs, completed, pullbacks, strict=True):
            e, g = b._score_completed(h, comp, pullbacks=steps, **opts)
            energies.append(e)
            if needs_grad:
                gradients.append(g)
        # Each bound pose retains a trailing singleton axis, including per-term scores.
        res = (
            energies[0] if pack_batch is None else jnp.stack(energies).squeeze(axis=-1)
        )
        if not _dl.dlpack_all_finite(res.reshape(-1, 1), *gradients):
            raise ValueError("Nonfinite energy or gradient in tensor score")
        return res, tuple(gradients)

    def forward(xs):
        return evaluate(xs, False)[0]

    if not sum_terms or not any(isinstance(h, jax.core.Tracer) for h in heavies):
        return forward(heavies)
    dtypes = tuple(h.dtype for h in heavies)

    def backward(grads, cot):
        out = tuple(
            (g * cot[i].astype(g.dtype)).astype(dt)
            for i, (g, dt) in enumerate(zip(grads, dtypes, strict=True))
        )
        return (out,)

    score = jax.custom_vjp(forward)
    score.defvjp(lambda xs: evaluate(xs, True), backward)
    return score(heavies)
