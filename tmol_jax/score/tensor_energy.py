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
from tmol_core.scoring.tensor_leaf import (
    compute_free_ion_displacements_numpy,
    hydrogen_positions,
    place_context_frames,
    prepare_tensor_leaf_plan_numpy,
)
from tmol_core.scoring.tensor_energy import (
    BaseEnergyTensorPlan,
    BaseBoundCoordinates,
    BaseTensorModule,
    BaseScoringTensorParameters,
    is_zstd_tensor_record,
    read_record_numpy,
    validate_pose_coords,
)
from tmol_core.scoring.tensor_store import BaseEnergyTensorStore
from tmol_jax._dlpack import (
    dlpack_all_finite,
    dlpack_anneal,
    dlpack_build_ig,
    dlpack_call_ffi,
    dlpack_gather_rows,
    dlpack_scatter_rows,
)
from tmol_jax._ffi import resolve_device
from tmol_jax.pack._native import copy_conformer_rows, correct_conformer_chi
from tmol_jax.pack.packing import anneal_cpu, cuda_phase_seeds
from tmol_jax.pack.rotamers import _eager_forward, _eager_inverse
from tmol_jax.score import _tensor_export
from tmol_jax.score._tensor_scorer import (
    _array_bytes,
    _convert_mode,
    _JaxRotamerScorer,
    _JaxWholePoseScorer,
)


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


def _compress_row_copy_plan(
    src_idx: np.ndarray, dst_idx: np.ndarray, device: jax.Device
) -> tuple[jax.Array, jax.Array, jax.Array, int] | None:
    src = np.asarray(src_idx, dtype=np.int64).ravel()
    dst = np.asarray(dst_idx, dtype=np.int64).ravel()
    n = int(src.size)
    if n == 0:
        return None
    breaks = np.flatnonzero((np.diff(src) != 1) | (np.diff(dst) != 1)) + 1
    starts = np.r_[0, breaks]
    s_off, d_off, p_off = jax.device_put(
        (
            check_int32(src[starts], "copy source exceeds int32"),
            check_int32(dst[starts], "copy target exceeds int32"),
            check_int32(np.r_[starts, n], "copy offset exceeds int32"),
        ),
        device,
    )
    return s_off, d_off, p_off, n


class ScoringTensorParameters(BaseScoringTensorParameters):
    """Deduplicated global and block-type score tables loaded once per JAX device."""

    _backend_name = "jax"
    _move = staticmethod(jax.device_put)

    @property
    def nbytes(self) -> int:
        src = self._derived.values() if self._derived else self._tables.values()
        return sum(int(a.nbytes) for a in src)

    _to_numpy = staticmethod(_jax_to_numpy)

    @staticmethod
    def _local(value):
        if not isinstance(value, np.ndarray):
            raise ValueError("Unsupported scoring argument")
        # Pose indices and cached palette tables can be mutable NumPy arrays.
        return np.array(value, order="C", copy=True)

    @staticmethod
    def _resolve_device(device):
        target = resolve_device(device)
        if target.platform not in ("cpu", "gpu"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        return target

    @staticmethod
    def _table(raw, device):
        if not isinstance(raw, (np.ndarray, jax.Array)):
            raise ValueError("Corrupt shared scoring tensor")
        return np.asarray(raw, order="C")

    @staticmethod
    def _read(path, max_bytes):
        if not is_zstd_tensor_record(path):
            raise ValueError(
                f"Legacy PyTorch parameter archive {path.name} cannot be loaded in "
                "Torch-free JAX; seal or save parameters.bin instead"
            )
        return read_record_numpy(path, max_bytes=max_bytes)[0]


def _place_context_frames_jax(coords, frames):
    return place_context_frames(coords, frames, jnp, in_place=False)


def _place_hydrogens_jax(coords, frames):
    pose, target, xyz = hydrogen_positions(coords, frames, jnp)
    return coords.at[pose, target].set(xyz)


def _place_free_ions_jax(coords, placements):
    for metal, targets, disp in placements:
        coords = coords.at[0, targets].set(coords[0, metal] + disp)
    return coords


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
        return dlpack_call_ffi(
            "tmol_leaf_atoms",
            (coords, *args, *cotangent),
            jax.ShapeDtypeStruct(coords.shape, coords.dtype),
            attrs={"operation": len(cotangent), "extent": 0, "width": 0},
        )

    if pullbacks is not None:
        pullbacks.append(run)
    return run()


def _coordinate_vjp(steps, gradient, source=None):
    for back in reversed(steps):
        gradient = back(gradient)
    if source is not None:
        return dlpack_gather_rows(gradient[0], source)
    return gradient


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
        out = evaluate(x, steps)
        return out, tuple(jax.tree_util.Partial(back) for back in steps)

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
            return jax.device_put(
                jax.tree.map(lambda arr: _convert_mode(arr, "raw"), arrays), device
            )

        self.leaf_args = stage(raw_args)
        mask_shape = tuple(int(d) for d in np.asarray(raw_args[1]).shape)
        self._nan_template = jax.device_put(
            np.full((*mask_shape, 3), np.nan, dtype=np.float32), device
        )
        self._heavy_copy = _compress_row_copy_plan(
            np.arange(self.n_heavy, dtype=np.int64), src_np, device
        )
        self.terminal_frames = tuple(leaf_state["terminal_frames"])
        self.hydrogen_frames = stage(leaf_state["hydrogen_frames"])
        self.metal_frames = leaf_state.get("metal_frames", ())
        self.post_leaf_steps = tuple(
            (kind, stage(payload) if kind == "icoor" else payload)
            for kind, payload in leaf_state.get("post_leaf_steps", ())
        )

    def __call__(
        self, heavy: jax.Array, pullbacks=None, *, _check_finite: bool = True
    ) -> jax.Array:
        if (
            heavy.shape != (self.n_heavy, 3)
            or heavy.dtype != jnp.float32
            or heavy.device != self.device
        ):
            raise ValueError("Heavy coordinates differ from the prepared layout")
        if self._heavy_copy is not None:
            s_off, d_off, p_off, n_rows = self._heavy_copy
            coords = copy_conformer_rows(
                self._nan_template[0], heavy, s_off, d_off, p_off, n_rows=n_rows
            )[None, :, :]
        else:
            coords = self._nan_template
        coords = _place_frames(
            _place_context_frames_jax, coords, self.terminal_frames, pullbacks
        )
        built = _place_leaves(coords, self.leaf_args, pullbacks)
        for kind, pl in self.post_leaf_steps:
            if kind == "icoor":
                built = _place_leaves(built, (*pl, *self.leaf_args[2:]), pullbacks)
            else:
                built = _place_frames(_place_context_frames_jax, built, pl, pullbacks)
        result = _place_frames(
            _place_hydrogens_jax, built, self.hydrogen_frames, pullbacks
        )
        if self.metal_frames:
            # The fitted ion orientation is discrete. Its center stays live.
            xyz = np.asarray(result)
            anchors = [xyz[0, f[2]] for f in self.metal_frames]
            placements = [
                (
                    m,
                    np.asarray(t, np.int32),
                    jax.device_put(np.asarray(d, np.float32), self.device),
                )
                for m, t, d in compute_free_ion_displacements_numpy(
                    anchors, self.metal_frames
                )
            ]
            result = _place_frames(_place_free_ions_jax, result, placements, pullbacks)
        if _check_finite and not dlpack_all_finite(result.reshape(-1, 3)):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return result


class _JaxOptHConformerPlan:
    def __init__(self, conf_state: dict[str, Any], device: jax.Device) -> None:
        self.device = device
        self.coordinate_shape = tuple(conf_state["coordinate_shape"])
        original = conf_state["original_forest"]
        self._orig_ids, self._inv_indices = jax.device_put(
            (original[0][1:], tuple(original[i] for i in (2, 3, 4, 5, 1))), device
        )
        forest = conf_state["conformer_forest"]
        cids_np = forest[1:, 0]
        self._forest, self._conformer_ids, nodes, scans = jax.device_put(
            (forest, cids_np, conf_state["nodes"], conf_state["scans"]), device
        )
        self._scan = (nodes, scans, conf_state["generations"])
        dof_src_np = conf_state["dof_source"]
        self.n_total = len(dof_src_np)
        self.dof_source = jax.device_put(check_int32(dof_src_np), device)

        chi_t_np = np.asarray(conf_state["chi_target"], np.int64)
        chi_i_np = np.ascontiguousarray(conf_state["chi_initial"], np.float32)
        self.chi_initial_col = jax.device_put(chi_i_np.reshape(-1, 1), device)
        self._chi_copy = _compress_row_copy_plan(
            np.arange(chi_t_np.size, dtype=np.int64), chi_t_np * 9 + 3, device
        )

        sel = conf_state["correction_valid"]
        self._correction = None
        if sel.any():
            r2k = np.zeros(self.n_total, dtype=np.int32)
            r2k[cids_np] = np.arange(1, cids_np.size + 1)
            target = check_int32(conf_state["correction_target"][sel])
            layout = flat_chi_correction(
                target,
                r2k[conf_state["correction_atoms"][sel]],
                self.n_total,
                np.zeros(1, np.int32),
                np.arange(target.size, dtype=np.int32),
            )
            chi = conf_state["chi_intended"][sel].astype(np.float32)
            self._correction = jax.device_put((chi[None], layout), device)
        self._row_copy = _compress_row_copy_plan(
            conf_state["copy_source"], conf_state["copy_target"], device
        )

    def build(self, coords: jax.Array) -> jax.Array:
        validate_pose_coords(coords, self.coordinate_shape, self.device, jnp.float32)
        flat = coords.reshape(-1, 3)
        orig_dofs = _eager_inverse(flat, self._orig_ids, self._inv_indices)
        dofs = dlpack_gather_rows(orig_dofs, self.dof_source, leading_zero=True)
        if self._chi_copy is not None:
            s_off, d_off, p_off, n_rows = self._chi_copy
            dofs = copy_conformer_rows(
                dofs.reshape(-1, 1),
                self.chi_initial_col,
                s_off,
                d_off,
                p_off,
                n_rows=n_rows,
            ).reshape(self.n_total + 1, 9)
        if self._correction is not None:
            chi, layout = self._correction
            dofs = correct_conformer_chi(
                dofs, chi, _eager_forward(dofs, self._forest, self._scan), *layout
            )
        kto = _eager_forward(dofs, self._forest, self._scan)
        res = dlpack_scatter_rows(kto, self._conformer_ids, self.n_total, src_offset=1)
        if self._row_copy is not None:
            s_off, d_off, p_off, n_rows = self._row_copy
            res = copy_conformer_rows(res, flat, s_off, d_off, p_off, n_rows=n_rows)
        return res


class _JaxBoundOptH(BaseTensorOptH):
    _cat = staticmethod(jnp.concatenate)

    def __init__(self, pk_state, parameters):
        self.device = dev = parameters.device
        self.plat = "cuda" if dev.platform == "gpu" else dev.platform
        conf = pk_state["conformers"]
        self._prepare_topology(conf["rotamer_indices"], pk_state["topology"], self.plat)
        if self._has_molten_blocks:
            self.conformers = _JaxOptHConformerPlan(conf, dev)
            self.scorer = _JaxRotamerScorer(
                pk_state["scoring"], parameters, self.conformers.n_total
            )

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.plat != "cuda" or not self._has_molten_blocks:
            return 0
        layout = _array_bytes(self._ig, vars(self.conformers))
        return layout + self.scorer._local_gpu_bytes

    def _gather_chosen(
        self, rot_coords: jax.Array, top_assign_np: np.ndarray
    ) -> jax.Array:
        base, stride, slot = self._layout
        src = base + stride * top_assign_np[slot]
        return dlpack_gather_rows(rot_coords, jax.device_put(src, self.device))[None]

    def _anneal(self, graph, indices, values, seeds, trajectories):
        from tmol_jax.pack.graph import _annealing_arguments, _graph_from_arrays

        layout, max_rots = graph
        arrays = dlpack_build_ig(
            (*layout, indices, values), bump_check=False, chunk_size=self.chunk_size
        )
        args = _annealing_arguments(_graph_from_arrays(arrays, self.chunk_size))
        if self.plat == "cpu":
            words = np.random.RandomState(seeds[0] & 0xFFFFFFFF).randint(
                0, 1 << 32, 2, dtype=np.uint64
            )
            _, assign = anneal_cpu(
                *args,
                chunk_size=self.chunk_size,
                seed=(int(words[0]) << 32) | int(words[1]),
                n_trajectories=trajectories,
            )
        else:
            # Draw once per distinct seed, keeping a row per pose for the CUDA RNG.
            rows = {s: cuda_phase_seeds(s & ((1 << 64) - 1), 0) for s in set(seeds)}
            phases = np.stack([rows[s] for s in seeds])
            _, assign = dlpack_anneal(
                (*args, jax.device_put(phases, self.device)),
                platform="cuda",
                chunk_size=self.chunk_size,
                max_rotamers=max_rots,
                n_trajectories=trajectories,
            )
        return np.asarray(assign[:, 0, :], np.int32)

    @staticmethod
    def _put_shifts(shifts, device):
        return jax.device_put(tuple(shifts), device)

    @classmethod
    def _ig_tensors(cls, rot, device):
        counts = rot["n_rots_for_block"]
        # The CUDA annealer sizes its work by retained rotamers per pose.
        max_rots = np.where(counts > 1, counts, 0).sum(axis=1).max()
        layout = tuple(check_int32(rot[k]) for k in cls._layout_fields)
        return jax.device_put(layout, device), int(max_rots)


class _BoundCoordinates(BaseBoundCoordinates):
    _float_dtypes = (jnp.float32, jnp.float64)
    _tracers = (jax.core.Tracer,)

    _bind_leaf = _JaxLeafPlan
    _bind_opth = _JaxBoundOptH

    def _make_hydrogen_mask(self, hydrogen):
        mask = np.zeros(self.coordinate_shape[:2], np.bool_)
        mask[0, hydrogen] = True
        return jax.device_put(mask, self._leaf.device)

    def complete(self, heavy_coords: jax.Array) -> jax.Array:
        h = self.heavy_coords(heavy_coords)
        return _coordinate_call(
            self._leaf, h.astype(jnp.float32), self.source_heavy_to_packed
        )

    def optimize_hydrogens(self, coords: jax.Array, seed: int = 0) -> jax.Array:
        seed = validate_seed(seed)

        def apply(x, steps):
            self._check_opth_layout(x)
            res = self._apply_opth(x, seed, steps)
            checked = () if res is x else (res.reshape(-1, 3),)
            if not dlpack_all_finite(x.reshape(-1, 3), *checked):
                raise ValueError("Nonfinite coordinates in tensor OptH")
            return res

        return _coordinate_call(apply, coords)

    def _rebuild_selected(self, coords, packed, pullbacks):
        args = self._leaf.leaf_args
        return _place_leaves(
            coords, (args[0], self._hydrogen_mask, *args[2:], packed), pullbacks
        )


class TensorModule(BaseTensorModule):
    """Reusable leaf, OptH or scoring module with portable parameter tables."""

    _param_cls = ScoringTensorParameters
    _coordinates_cls = _BoundCoordinates

    @staticmethod
    def _prepare_leaf(pose, source):
        def probe(coords, args):
            x, operands = jax.device_put((coords, args), pose.coords.device)
            return np.asarray(_place_leaves(x, operands, None))

        return prepare_tensor_leaf_plan_numpy(pose, source, run_leaf_probe=probe)

    _export_opth = staticmethod(_tensor_export._export_opth_packing_numpy)
    _prepare_scorer = staticmethod(_tensor_export._export_sfxn_numpy)

    @staticmethod
    def _bind_scorer(state, parameters, dtype=jnp.dtype(jnp.float32)):
        scorer = _JaxWholePoseScorer(state, parameters, dtype)
        return scorer, scorer.coordinate_shape, scorer._local_gpu_bytes


render_leaf_atom_module = TensorModule.render_leaf_atom_module
render_opt_h_module = TensorModule.render_opt_h_module
render_scoring_module = TensorModule.render_scoring_module


class EnergyTensorPlan(BaseEnergyTensorPlan):
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    _module_cls = TensorModule
    _param_cls = ScoringTensorParameters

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
        state, _ = read_record_numpy(Path(root), spec=spec, max_bytes=max_bytes)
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
            score_dtype = _resolve_jax_score_dtype(dtype)
            # The decoded record stays on the host. Count the arrays retained
            # by each stage on the device; the store applies its record-size floor.
            gpu_bytes = 0 if params.device.platform == "gpu" else None
            bound = self._bind(BoundEnergyTensors, params, score_dtype, gpu_bytes)
            if gpu_bytes is not None:
                bound._gpu_bytes += _array_bytes(vars(bound._leaf))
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
        live = completed.astype(self._score_dtype)
        hc = self._leaf._heavy_copy
        restore = (
            hc is not None and live.dtype == jnp.float64 and heavy.dtype == jnp.float64
        )
        if restore:
            live = copy_conformer_rows(live[0], heavy, *hc[:3], n_rows=hc[3])[None]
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
        source = self.source_heavy_to_packed
        g = g_full.astype(jnp.float32)
        if restore:
            g = copy_conformer_rows(
                g[0], jnp.zeros_like(heavy, dtype=g.dtype), *hc[:3], n_rows=hc[3]
            )[None]
        g_heavy = _coordinate_vjp(pullbacks, g, source)
        if restore:
            g_heavy = g_heavy + dlpack_gather_rows(g_full[0], source)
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
        return _score_heavies(
            (self,),
            (self.heavy_coords(heavy_coords),),
            (validate_seed(seed),),
            sum_terms,
            apply_weights,
        )

    __call__ = score


class EnergyTensorStore(BaseEnergyTensorStore):
    """Dataset-scale precompiled energy store with JAX device LRU and async prefetch."""

    _split_heavy = staticmethod(lambda x, sizes: jnp.split(x, np.cumsum(sizes[:-1])))
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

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
                "Tensor scoring requires eager coordinates (use jax.grad or jax.value_and_grad without jax.jit)"
            )
        if not dlpack_all_finite(*xs):
            raise ValueError("Nonfinite coordinates in tensor score")
        pullbacks = [[] if needs_grad else None for _ in xs]
        completed = [
            b._leaf(h.astype(jnp.float32), steps, _check_finite=False)
            for b, h, steps in zip(bounds, xs, pullbacks, strict=True)
        ]
        run_batch_opth(bounds, completed, seeds, pack_batch, pullbacks=pullbacks)
        energies, gradients = [], []
        for b, h, comp, steps in zip(bounds, xs, completed, pullbacks, strict=True):
            e, g = b._score_completed(
                h,
                comp,
                pullbacks=steps,
                sum_terms=sum_terms,
                apply_weights=apply_weights,
            )
            energies.append(e)
            if needs_grad:
                gradients.append(g)
        # Each bound pose retains a trailing singleton axis, including per-term scores.
        result = (
            energies[0] if pack_batch is None else jnp.stack(energies).squeeze(axis=-1)
        )
        if not dlpack_all_finite(result.reshape(-1, 1), *gradients):
            raise ValueError("Nonfinite energy or gradient in tensor score")
        return result, tuple(gradients)

    def forward(xs):
        return evaluate(xs, False)[0]

    if not sum_terms or not any(isinstance(h, jax.core.Tracer) for h in heavies):
        return forward(heavies)

    dtypes = tuple(h.dtype for h in heavies)

    def backward(grads, cotangent):
        return (
            tuple(
                (g * cotangent[i].astype(g.dtype)).astype(dtype)
                for i, (g, dtype) in enumerate(zip(grads, dtypes, strict=True))
            ),
        )

    score = jax.custom_vjp(forward)
    score.defvjp(lambda xs: evaluate(xs, True), backward)
    return score(heavies)
