"""Torch-free JAX precompiled EnergyTensorPlan, BoundEnergyTensors, and EnergyTensorStore."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import math
from pathlib import Path
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.pack.annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    validate_anneal_trajectories,
)
from tmol_core.pack.streaming import interaction_graph_chunk_size
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.plan import (
    PLAN_BACKBONE,
    PLAN_CARTBONDED,
    PLAN_DUNBRACK,
    PLAN_GENBONDED,
    PLAN_HAS_ATOM_PATHS,
    PLAN_HAS_DOWNSTREAM,
    PLAN_HAS_REF,
    PLAN_HBOND,
    PLAN_LJLK_ELEC,
    PLAN_LK_BALL,
    PLAN_NON_PAIR_SPECS,
    PLAN_SPEC_BY_CLASSNAME,
    PLAN_WEIGHT_COUNT,
    PLAN_WEIGHT_SLOT,
    plan_dunbrack_dihedrals_index,
)
from tmol_core.scoring.tensor_leaf import compute_free_ion_displacements_numpy
from tmol_core.scoring.tensor_store import (
    BaseEnergyTensorStore,
    BaseEnergyTensorStoreWriter,
    TENSOR_PLAN_SCHEMA,
    TENSOR_SCORE_SCHEMA,
    array_sha256_key,
    is_zstd_tensor_record,
    pack_batch_static_ig_numpy,
    precompute_static_retained_ig,
    read_record_numpy,
    tensor_runtime_id,
    write_tensor_record,
)
from tmol_jax._dlpack import (
    dlpack_all_finite,
    dlpack_anneal,
    dlpack_build_ig,
    dlpack_call_ffi,
    dlpack_combine_channels,
    dlpack_gather_rows,
    dlpack_rotamer_candidates,
    dlpack_scatter_rows,
)
from tmol_jax._ffi import (
    check_int32,
    encode_i64,
    i32_shape,
    jitted_stage,
    read_i64,
    resolve_device,
    wide_shape,
)
from tmol_jax.kinematics._native import _scan_workspace_size
from tmol_jax.pack._native import copy_conformer_rows
from tmol_jax.pack.packing import anneal_cpu, cuda_phase_seeds
from tmol_jax.pack.scoring import (
    RotamerDunbrackState,
    _eval_entry_raw_eager,
    _reference,
    sparse_bonded_scores,
    sparse_connection_scores,
    sparse_dunbrack_scores,
    sparse_hbond_values,
    sparse_lk_ball_values,
    sparse_na_torsion_scores,
    sparse_nonbonded_values,
)
from tmol_jax.score._native import (
    PreciseTermState,
    register,
    whole_pose_plan_energy,
    whole_pose_plan_workspace_sizes,
    workspace_sizes,
)
from tmol_jax.score.terms import (
    BackboneTorsionEnergyTerm,
    CartBondedEnergyTerm,
    DisulfideEnergyTerm,
    DunbrackEnergyTerm,
    ElecEnergyTerm,
    GenBondedEnergyTerm,
    HBondEnergyTerm,
    IndependentNonbondedState,
    LJLKEnergyTerm,
    LKBallEnergyTerm,
    MetalCoordinationEnergyTerm,
    NaTorsionEnergyTerm,
    NaTorsionTermState,
    pose_block_neighbors,
)

_BATCH_STATIC_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_BATCH_CACHE_LOCK = threading.Lock()


def _resolve_jax_score_dtype(dtype: Any = None) -> jnp.dtype:
    if dtype is None:
        return jnp.dtype(jnp.float64 if jax.config.x64_enabled else jnp.float32)
    dt = jnp.dtype(dtype)
    if dt not in (jnp.dtype(jnp.float32), jnp.dtype(jnp.float64)):
        raise ValueError("dtype must be float32 or float64")
    if dt == jnp.dtype(jnp.float64) and not jax.config.x64_enabled:
        raise ValueError("float64 coordinates require jax_enable_x64=True")
    return dt


def _device_platform(device: jax.Device) -> str:
    return "cuda" if device.platform == "gpu" else device.platform


def _jax_to_numpy(val: Any) -> np.ndarray | None:
    if isinstance(val, (jax.Array, np.ndarray)):
        return np.ascontiguousarray(np.asarray(val))
    return None


def _pad_axis1_np(arr: np.ndarray, width: int, fill: int = -1) -> np.ndarray:
    if arr.shape[1] >= width:
        return np.ascontiguousarray(arr)
    pad = [(0, 0)] * arr.ndim
    pad[1] = (0, width - arr.shape[1])
    return np.ascontiguousarray(np.pad(arr, pad, constant_values=fill))


def _term_lanes(term: dict[str, Any]) -> int:
    return int(term["shape"][0]) if term.get("zero") else int(term["n_score_types"])


def _compress_row_copy_plan(
    src_idx: np.ndarray, dst_idx: np.ndarray, device: jax.Device
) -> tuple[jax.Array, jax.Array, jax.Array, int] | None:
    src = np.asarray(src_idx, dtype=np.int64).ravel()
    dst = np.asarray(dst_idx, dtype=np.int64).ravel()
    n = int(src.size)
    if n == 0:
        return None
    breaks = (
        np.flatnonzero((np.diff(src) != 1) | (np.diff(dst) != 1)) + 1
        if n > 1
        else np.empty(0, dtype=np.int64)
    )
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


def _convert_mode(raw: np.ndarray, mode: str) -> np.ndarray:
    if mode == "i32":
        return check_int32(raw, "scoring index exceeds int32")
    if mode == "f32":
        return raw.astype(np.float32, copy=False) if raw.dtype.kind == "f" else raw
    if mode == "f64":
        return raw.astype(np.float64, copy=False) if raw.dtype.kind == "f" else raw
    if mode == "poly":
        return np.ascontiguousarray(raw, dtype=np.float64).view(np.uint8)
    if mode == "i64_u8":
        return encode_i64(raw)
    if raw.dtype == np.int64:
        return check_int32(raw, "scoring index exceeds int32")
    if raw.dtype == np.float64 and not jax.config.x64_enabled:
        return raw.astype(np.float32, copy=False)
    return raw


class ScoringTensorParameters:
    """Deduplicated global and block-type score tables loaded once per JAX device."""

    def __init__(self, runtime_id: str | None = None) -> None:
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if not rid:
            raise ValueError("An explicit qualified runtime identity is required")
        self.runtime_id = rid
        self.device = resolve_device("cpu")
        self._host_tables: dict[str, np.ndarray] = {}
        self._dev_cache: dict[tuple[str, str], jax.Array] = {}
        self._sealed = False

    @property
    def nbytes(self) -> int:
        src = (
            self._dev_cache.values() if self._dev_cache else self._host_tables.values()
        )
        return sum(int(a.nbytes) for a in src)

    def _add(self, arr: np.ndarray | jax.Array) -> str:
        if self._sealed:
            raise ValueError("A loaded parameter bundle cannot be extended")
        np_arr = np.ascontiguousarray(np.asarray(arr))
        key = array_sha256_key(np_arr)
        if key not in self._host_tables:
            self._host_tables[key] = np_arr.copy()
        return key

    def _host(self, key: str) -> np.ndarray:
        return self._host_tables[key]

    def _resolve(self, key: str, mode: str = "raw") -> jax.Array:
        ck = (mode, key)
        if (hit := self._dev_cache.get(ck)) is not None:
            return hit
        arr = _convert_mode(self._host_tables[key], mode)
        dev_arr = jax.device_put(np.ascontiguousarray(arr), self.device)
        self._dev_cache[ck] = dev_arr
        return dev_arr

    def to(self, device: jax.Device | str) -> ScoringTensorParameters:
        target = resolve_device(device)
        if target.platform not in ("cpu", "gpu"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        res = type(self)(self.runtime_id)
        res.device, res._sealed = target, self._sealed
        res._host_tables = dict(self._host_tables)
        res._dev_cache = {
            ck: jax.device_put(arr, target) for ck, arr in self._dev_cache.items()
        }
        return res

    def save(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": TENSOR_SCORE_SCHEMA,
            "kind": "parameters",
            "runtime_id": self.runtime_id,
            "tables": self._host_tables,
        }
        return write_tensor_record(target, payload, to_numpy=_jax_to_numpy)

    @classmethod
    def _from_tables(
        cls,
        rid: str,
        tables: dict[str, Any],
        device: jax.Device,
        *,
        verify_keys: bool = True,
    ) -> ScoringTensorParameters:
        if not rid or device.platform not in ("cpu", "gpu"):
            raise ValueError("Invalid runtime_id or unsupported device")
        res = cls(rid)
        res.device = device
        for k, raw in tables.items():
            if not isinstance(raw, (np.ndarray, jax.Array)):
                raise ValueError("Corrupt shared scoring tensor")
            arr = np.ascontiguousarray(np.asarray(raw))
            if verify_keys and array_sha256_key(arr) != k:
                raise ValueError("Corrupt shared scoring tensor")
            res._host_tables[k] = arr
        res._sealed = True
        return res

    @classmethod
    def load(
        cls,
        path: str | Path,
        runtime_id: str | None = None,
        *,
        max_bytes: int = 512 * 2**20,
        device: jax.Device | str | None = None,
        _verify_keys: bool = True,
    ) -> ScoringTensorParameters:
        rid = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        resolved = resolve_device(device)
        if not rid or resolved.platform not in ("cpu", "gpu"):
            raise ValueError("Invalid runtime_id or unsupported device")
        p = Path(path)
        if not is_zstd_tensor_record(p):
            raise ValueError(
                f"Legacy PyTorch parameter archive {p.name} cannot be loaded in "
                "Torch-free JAX; seal or save parameters.bin instead"
            )
        st, _ = read_record_numpy(p, max_bytes=max_bytes)
        if (
            type(st) is not dict
            or st.get("schema") != TENSOR_SCORE_SCHEMA
            or st.get("runtime_id") != rid
            or st.get("kind") != "parameters"
            or type(st.get("tables")) is not dict
        ):
            raise ValueError("Tensor scoring schema, runtime or artifact kind differs")
        return cls._from_tables(rid, st["tables"], resolved, verify_keys=_verify_keys)


# ---------------------------------------------------------------------------
# Leaf placement, OptH conformers, 1-pass rotamer scoring, & WholePosePlan
# ---------------------------------------------------------------------------


def _place_context_frames_jax(coords: jax.Array, frames: tuple[Any, ...]) -> jax.Array:
    if not frames:
        return coords

    def ref_xyz(cur: jax.Array, ref: Any) -> jax.Array:
        if not isinstance(ref, tuple):
            return cur[0, int(ref)]
        kind, origin, through = ref
        o = cur[0, int(origin)]
        if kind == "perp" and through is not None:
            axis = cur[0, int(through)] - o
            axis = axis / jnp.linalg.norm(axis, axis=-1, keepdims=True)
            other = jax.nn.one_hot(jnp.argmin(jnp.abs(axis)), 3, dtype=o.dtype)
            return o + jnp.cross(axis, other)
        return o + jnp.array(
            [1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0], o.dtype
        )

    cur = coords
    for atom, (a, b, c), dist, theta, phi in frames:
        pa, pb, pc = ref_xyz(cur, a), ref_xyz(cur, b), ref_xyz(cur, c)
        bc = (pc - pb) / jnp.linalg.norm(pc - pb, axis=-1, keepdims=True)
        n = jnp.cross(pb - pa, bc)
        n = n / jnp.linalg.norm(n, axis=-1, keepdims=True)
        m = jnp.cross(n, bc)
        xyz = pc + dist * (
            -math.cos(theta) * bc
            + math.sin(theta) * math.cos(phi) * m
            + math.sin(theta) * math.sin(phi) * n
        )
        cur = cur.at[0, int(atom)].set(xyz)
    return cur


def _place_hydrogens_jax(coords: jax.Array, frames: tuple[Any, ...]) -> jax.Array:
    if not frames:
        return coords
    pose, target, parent_idx, distance, neighbors = frames
    parent = coords[pose, parent_idx]

    def directions(indices: jax.Array, valid: jax.Array) -> jax.Array:
        vec = coords[pose[:, None], indices] - parent[:, None]
        vec = jnp.where(valid[..., None], vec, jnp.ones_like(vec))
        unit = vec / jnp.linalg.norm(vec, axis=-1, keepdims=True)
        return jnp.where(valid[..., None], unit, 0.0).sum(axis=1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    placed = parent - distance * acc / jnp.linalg.norm(acc, axis=-1, keepdims=True)
    return coords.at[pose, target].set(placed)


def _place_free_ions_jax(coords: jax.Array, frames: tuple[Any, ...]) -> jax.Array:
    if not frames:
        return coords
    c_np = np.asarray(coords)
    anchor_xyz = [c_np[0, anchors] for (_m, _t, anchors, *_r) in frames]
    cur = coords
    for metal, targets, disp in compute_free_ion_displacements_numpy(
        anchor_xyz, frames
    ):
        disp_d = jax.device_put(np.asarray(disp, dtype=np.float32), coords.device)
        cur = cur.at[0, np.asarray(targets, dtype=np.int32)].set(
            cur[0, int(metal)] + disp_d
        )
    return cur


class _JaxLeafPlan:
    def __init__(self, leaf_state: dict[str, Any], device: jax.Device) -> None:
        self.device = device
        src_np = np.asarray(leaf_state["source"], dtype=np.int64)
        self.n_heavy = int(src_np.size)
        self.source = jax.device_put(
            check_int32(src_np, "heavy atom index exceeds int32"), device
        )
        raw_args = leaf_state["leaf_args"]
        self.leaf_args = tuple(
            jax.device_put(
                np.ascontiguousarray(
                    check_int32(x) if np.asarray(x).dtype == np.int64 else np.asarray(x)
                ),
                device,
            )
            for x in raw_args
        )
        mask_shape = tuple(int(d) for d in np.asarray(raw_args[1]).shape)
        self._nan_template = jax.device_put(
            np.full((*mask_shape, 3), np.nan, dtype=np.float32), device
        )
        self._heavy_copy = _compress_row_copy_plan(
            np.arange(self.n_heavy, dtype=np.int64), src_np, device
        )
        self.terminal_frames = tuple(leaf_state["terminal_frames"])
        raw_hf = tuple(leaf_state["hydrogen_frames"])
        self.hydrogen_frames: tuple[Any, ...] = (
            (
                jax.device_put(check_int32(raw_hf[0]), device),
                jax.device_put(check_int32(raw_hf[1]), device),
                jax.device_put(check_int32(raw_hf[2]), device),
                jax.device_put(np.ascontiguousarray(raw_hf[3], np.float32), device),
                tuple(
                    (
                        jax.device_put(check_int32(ni), device),
                        jax.device_put(np.ascontiguousarray(nv, bool), device),
                    )
                    for ni, nv in raw_hf[4]
                ),
            )
            if raw_hf
            else ()
        )
        self.metal_frames = tuple(
            (
                int(m),
                tuple(int(x) for x in tg),
                np.asarray(anc, dtype=np.int64),
                tuple(int(x) for x in fl),
                verts,
                dists,
            )
            for (m, tg, anc, fl, verts, dists) in leaf_state.get("metal_frames", ())
        )
        self.post_leaf_steps = tuple(
            (
                (
                    "icoor",
                    (
                        jax.device_put(np.ascontiguousarray(pl[0], bool), device),
                        jax.device_put(np.ascontiguousarray(pl[1], bool), device),
                    ),
                )
                if kind == "icoor"
                else (kind, pl)
            )
            for kind, pl in leaf_state.get("post_leaf_steps", ())
        )

    def __call__(self, heavy: jax.Array, *, _check_finite: bool = True) -> jax.Array:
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
        coords = _place_context_frames_jax(coords, self.terminal_frames)
        attrs = {"operation": np.int64(0), "extent": np.int64(0), "width": np.int64(0)}
        out_spec = jax.ShapeDtypeStruct(coords.shape, jnp.float32)
        built = dlpack_call_ffi(
            "tmol_leaf_atoms", (coords, *self.leaf_args), out_spec, attrs=attrs
        )
        for kind, pl in self.post_leaf_steps:
            if kind == "icoor":
                built = dlpack_call_ffi(
                    "tmol_leaf_atoms",
                    (built, pl[0], pl[1], *self.leaf_args[2:]),
                    out_spec,
                    attrs=attrs,
                )
            else:
                built = _place_context_frames_jax(built, pl)
        result = _place_free_ions_jax(
            _place_hydrogens_jax(built, self.hydrogen_frames), self.metal_frames
        )
        if _check_finite and not dlpack_all_finite(result.reshape(-1, 3)):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return result


def _dihedral_rad_np(xyz: np.ndarray) -> np.ndarray:
    p0, p1, p2, p3 = xyz[:, 0], xyz[:, 1], xyz[:, 2], xyz[:, 3]
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-12)
    v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
    w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
    return np.arctan2(np.sum(np.cross(b1_u, v) * w, axis=-1), np.sum(v * w, axis=-1))


class _JaxOptHConformerPlan:
    def __init__(self, conf_state: dict[str, Any], device: jax.Device) -> None:
        self.device, self.plat = device, _device_platform(device)
        self.coordinate_shape = tuple(int(d) for d in conf_state["coordinate_shape"])
        orig_f = tuple(
            np.ascontiguousarray(x, np.int32) for x in conf_state["original_forest"]
        )
        self._orig_count = int(orig_f[0].shape[0])
        self._orig_ids_tail = jax.device_put(orig_f[0][1:], device)
        self._inv_indices = jax.device_put(
            (orig_f[2], orig_f[3], orig_f[4], orig_f[5], orig_f[1]), device
        )
        self._ws_inv = int(
            workspace_sizes("tmol_inverse_kinematics", (self._orig_count,), 32)[0]
        )

        conf_f = np.ascontiguousarray(conf_state["conformer_forest"], np.int32)
        self.conformer_forest = jax.device_put(conf_f, device)
        cids_np = conf_f[1:, 0].astype(np.int64)
        self._conformer_ids = jax.device_put(check_int32(cids_np), device)
        self.nodes = jax.device_put(
            np.ascontiguousarray(conf_state["nodes"], np.int32), device
        )
        self.scans = jax.device_put(
            np.ascontiguousarray(conf_state["scans"], np.int32), device
        )
        gens_flat = tuple(
            int(x) for x in np.asarray(conf_state["generations"], np.int32).ravel()
        )
        self._gen_flat_np = np.asarray(gens_flat, dtype=np.int32)

        dof_src_np = np.asarray(conf_state["dof_source"], np.int64)
        self.n_total = int(dof_src_np.size)
        self._dof_count = self.n_total + 1
        self._ws_fwd = int(
            _scan_workspace_size(self.plat, self._dof_count, gens_flat, 32, False)
        )
        self.dof_source = jax.device_put(check_int32(dof_src_np), device)

        chi_t_np = np.asarray(conf_state["chi_target"], np.int64)
        chi_i_np = np.ascontiguousarray(conf_state["chi_initial"], np.float32)
        self.chi_initial_col = jax.device_put(chi_i_np.reshape(-1, 1), device)
        self._chi_copy = _compress_row_copy_plan(
            np.arange(chi_t_np.size, dtype=np.int64), chi_t_np * 9 + 3, device
        )

        sel = np.asarray(conf_state["correction_valid"], dtype=bool)
        corr_a = np.asarray(conf_state["correction_atoms"], dtype=np.int64)
        if corr_a.size > 0 and bool(sel.any()):
            r2k = np.zeros(self.n_total, dtype=np.int64)
            r2k[cids_np] = np.arange(1, cids_np.size + 1, dtype=np.int64)
            self._corr_target = np.asarray(conf_state["correction_target"], np.int64)[
                sel
            ]
            self._corr_kto_atoms = r2k[corr_a[sel]]
            self._corr_intended = np.asarray(conf_state["chi_intended"], np.float64)[
                sel
            ]
        else:
            self._corr_target = np.empty(0, dtype=np.int64)
            self._corr_kto_atoms = np.empty((0, 4), dtype=np.int64)
            self._corr_intended = np.empty(0, dtype=np.float64)

        self._row_copy = _compress_row_copy_plan(
            np.asarray(conf_state["copy_source"], np.int64),
            np.asarray(conf_state["copy_target"], np.int64),
            device,
        )

    def _forward_scan(self, dofs: jax.Array) -> jax.Array:
        return dlpack_call_ffi(
            "tmol_forward_kinematics",
            (dofs, self.conformer_forest, self.nodes, self.scans),
            (
                jax.ShapeDtypeStruct((self._dof_count, 3), jnp.float32),
                jax.ShapeDtypeStruct((self._dof_count, 16), jnp.float32),
                jax.ShapeDtypeStruct((self._ws_fwd,), np.uint8),
            ),
            attrs={"generations": self._gen_flat_np},
            keep_outputs=(True, False, False),
            platform=self.plat,
        )[0]

    def build_coords(self, coords: jax.Array) -> jax.Array:
        if (
            tuple(coords.shape) != self.coordinate_shape
            or coords.dtype != jnp.float32
            or coords.device != self.device
        ):
            raise ValueError(
                "Tensor OptH requires its prepared float32 coordinate layout and device"
            )
        flat = coords.reshape(-1, 3)
        orig = dlpack_gather_rows(flat, self._orig_ids_tail, leading_zero=True)
        orig_dofs = dlpack_call_ffi(
            "tmol_inverse_kinematics",
            (orig, *self._inv_indices),
            (
                jax.ShapeDtypeStruct((self._orig_count, 9), jnp.float32),
                jax.ShapeDtypeStruct((self._ws_inv,), np.uint8),
            ),
            keep_outputs=(True, False),
        )[0]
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
            ).reshape(self._dof_count, 9)
        if self._corr_kto_atoms.size > 0:
            kto_np = np.asarray(self._forward_scan(dofs), dtype=np.float64)
            # Match coord_dihedrals and the float32 conformer DOFs. The angle
            # rounds before the float64 subtraction in both Torch paths.
            measured = _dihedral_rad_np(kto_np[self._corr_kto_atoms]).astype(np.float32)
            delta = (
                (self._corr_intended - measured + np.pi) % (2.0 * np.pi) - np.pi
            ).astype(np.float32)
            dofs_np = np.asarray(dofs).copy()
            np.add.at(dofs_np[:, 3], self._corr_target, delta)
            dofs = jax.device_put(dofs_np, self.device)
        kto = self._forward_scan(dofs)
        res = dlpack_scatter_rows(kto, self._conformer_ids, self.n_total, src_offset=1)
        if self._row_copy is not None:
            s_off, d_off, p_off, n_rows = self._row_copy
            res = copy_conformer_rows(res, flat, s_off, d_off, p_off, n_rows=n_rows)
        return res


class _RefDecoder:
    """Compact decoder for ('local'|'shared'|'scalar', key) plan operand tables."""

    def __init__(
        self,
        local_np: Mapping[str, np.ndarray],
        parameters: ScoringTensorParameters,
        device: jax.Device,
        fmode: str = "f32",
    ) -> None:
        self.local_np = local_np
        self.parameters = parameters
        self.device = device
        self.fmode = fmode
        self.lcache: dict[tuple[str, str], jax.Array] = {}

    def raw(self, ref: tuple[str, Any]) -> Any:
        kind, item = ref
        if kind == "scalar":
            return item
        if kind == "local":
            return self.local_np[item]
        if kind == "shared":
            return self.parameters._host(item)
        raise ValueError("Invalid scoring tensor reference")

    def __call__(self, ref: tuple[str, Any], mode: str = "raw") -> Any:
        kind, item = ref
        if kind == "scalar":
            return item
        if kind == "shared":
            return self.parameters._resolve(item, mode)
        if kind != "local":
            raise ValueError("Invalid scoring tensor reference")
        ck = (mode, item)
        if (hit := self.lcache.get(ck)) is not None:
            return hit
        dev_arr = jax.device_put(
            np.ascontiguousarray(_convert_mode(self.local_np[item], mode)), self.device
        )
        self.lcache[ck] = dev_arr
        return dev_arr

    def many(
        self, refs: Sequence[tuple[str, Any]], idxs: Sequence[int], mode: str
    ) -> tuple[Any, ...]:
        return tuple(self(refs[i], mode) for i in idxs)

    def auto(self, refs: Sequence[tuple[str, Any]]) -> tuple[Any, ...]:
        return tuple(
            self(r, self.fmode if self.raw(r).dtype.kind == "f" else "i32")
            for r in refs
        )

    def pad(self, ref: tuple[str, Any], width: int, fill: int = -1) -> jax.Array:
        arr = check_int32(self.raw(ref))
        return jax.device_put(_pad_axis1_np(arr, width, fill), self.device)


def _infer_ports(
    by_name: Mapping[str, Any],
    dec: _RefDecoder,
    *,
    get_term: Callable[[Any], dict[str, Any]],
) -> int:
    for k_c, idx_c in (
        ("CartBonded", 0),
        ("GenBonded", 0),
        ("Dunbrack", 0),
        ("BackboneTorsion", 1),
        ("LKBall", 0),
        ("HBond", 0),
        ("MetalCoordination", 0),
        ("Disulfide", 1),
    ):
        if k_c in by_name:
            return int(dec.raw(get_term(by_name[k_c])["arguments"][idx_c]).shape[2])
    if "LJLK" in by_name:
        return int(dec.raw(get_term(by_name["LJLK"])["arguments"][1]).shape[3])
    return 0


def _bind_rotamer_connection(
    cname: str,
    p: Sequence[Any],
    c: Sequence[Any],
    c_refs: Sequence[Any],
    rot_head: tuple[Any, ...],
    ports: int,
    n_rot_atoms: int,
    dec: _RefDecoder,
) -> tuple[Any, Any]:
    is_metal = cname == "MetalCoordination"
    base_p = (
        (
            *rot_head,
            dec(p[0], "i32"),
            dec.pad(p[1], ports, -1),
            *dec.auto(p[2:11]),
            c[4],
            c[5],
            c[6],
            c[9],
        )
        if is_metal
        else (
            *rot_head,
            dec(p[1], "i32"),
            dec(p[2]),
            dec.pad(p[3], ports, -1),
            dec(p[4], "f32"),
            c[4],
            c[5],
            c[6],
            c[9],
        )
    )
    fam = "metal" if is_metal else "disulfide"
    dummy_xyz = jax.device_put(np.zeros((n_rot_atoms, 3), dtype=np.float32), dec.device)
    topo_tgt = f"tmol_{fam}_rotamer_topology"
    n_rots_tot = int(dec.raw(c_refs[0]).shape[0])
    counts = jitted_stage(
        (dummy_xyz, *base_p, c[11]),
        target=topo_tgt,
        operation=0,
        outputs=wide_shape(n_rots_tot),
    )
    host_c = read_i64(counts).reshape(-1)
    total_c, largest = int(host_c.sum()), int(host_c.max(initial=0))
    offs = jax.device_put(
        encode_i64(np.cumsum(host_c, dtype=np.int64) - host_c), dec.device
    )
    indices, identities = jitted_stage(
        (dummy_xyz, *base_p, counts, offs, c[11]),
        target=topo_tgt,
        operation=1,
        outputs=(i32_shape(3, total_c), i32_shape(3 if is_metal else 2, total_c)),
        extent=largest,
        width=n_rots_tot * largest,
    )
    return (f"tmol_rotamer_{fam}", 1, (*base_p, identities), 0.0), indices


class _JaxRotamerScorer:
    """Zero-compile 1-pass eager DLPack rotamer scorer bound from plan tensors."""

    def __init__(  # noqa: C901
        self,
        st: dict[str, Any],
        parameters: ScoringTensorParameters,
        n_rot_atoms: int,
    ) -> None:
        if (
            st.get("schema") != TENSOR_SCORE_SCHEMA
            or st.get("runtime_id") != parameters.runtime_id
            or st.get("kind") != "plan"
            or not st.get("rotamers")
        ):
            raise ValueError("Incompatible rotamer tensor scoring schema")
        self.device = dev = parameters.device
        self.is_gpu = dev.platform == "gpu"
        dec = _RefDecoder(st["tensors"], parameters, dev, "f32")
        w_np = np.asarray(dec.raw(st["weights"]), np.float32).ravel()

        by_name: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {}
        ordered_names: list[str] = []
        row = 0
        for term in st["terms"]:
            n_st = _term_lanes(term)
            tw = tuple(float(x) for x in w_np[row : row + n_st])
            row += n_st
            if not term.get("zero") and any(tw):
                by_name[term["name"]] = (term, tw)
                ordered_names.append(term["name"])

        self.entries: list[tuple[tuple[int, ...], Callable, Any, bool, float]] = []
        self._entry_weights: list[tuple[float, ...]] = []
        self._diag_cache: dict[str, jax.Array] = {}
        self._sphere_inputs: tuple[jax.Array, ...] | None = None
        self._pair_static: tuple[jax.Array, ...] | None = None
        self._n_candidates = 0

        if not ordered_names:
            self._reaches: tuple[float, ...] = ()
            self._cand_slots: tuple[int | None, ...] = ()
            return

        c_refs = by_name[ordered_names[0]][0]["common"]
        c = [dec(r, "i32") if i < 12 else dec(r) for i, r in enumerate(c_refs)]
        rot_common = (c[0], c[4], c[5], c[6], c[3], c[10])
        rot_head = (c[0], c[10], c[3])
        poses, blocks = np.asarray(dec.raw(c_refs[3])).shape
        self._n_candidates = int(poses * blocks * (blocks + 1) // 2)
        ports = _infer_ports(by_name, dec, get_term=lambda v: v[0])

        for k_na, idx_na in (("LJLK", 2), ("Elec", 2), ("LKBall", 1), ("HBond", 3)):
            if k_na in by_name:
                n_atoms_bt = dec(by_name[k_na][0]["arguments"][idx_na], "i32")
                self._sphere_inputs = (c[0], c[6], n_atoms_bt, c[9], c[10])
                self._pair_static = (c[3], c[9], c[10], c[11])
                break

        fuse_nb = "LJLK" in by_name and "Elec" in by_name
        fused_done = False
        bonded_cand: tuple[jax.Array, jax.Array] | None = None

        for cname in ordered_names:
            term, tw = by_name[cname]
            p, sel = term["arguments"], tuple(range(len(tw)))
            if fuse_nb and cname in ("LJLK", "Elec"):
                if fused_done:
                    continue
                fused_done = True
                (lj_t, lj_w), (el_t, el_w) = by_name["LJLK"], by_name["Elec"]
                lp, ep = lj_t["arguments"], el_t["arguments"]
                pair_w = jax.device_put(np.asarray([*lj_w, *el_w], np.float32), dev)
                params = (
                    *rot_common,
                    dec(lp[0], "i32"),
                    dec(lp[1]),
                    *dec.many(lp, (2, 5, 6), "i32"),
                    dec.pad(lp[7], ports, -1),
                    *dec.many(lp, (8, 9), "i32"),
                    *dec.many(lp, (10, 11), "f32"),
                    dec(ep[3], "f32"),
                    *dec.many(ep, (6, 7), "i32"),
                    dec(ep[9], "f32"),
                    pair_w,
                )
                reach = max(float(lj_t["cutoff"]), float(el_t["cutoff"]))
                tgt = "tmol_rotamer_nonbonded_weighted" + (
                    "_precise" if self.is_gpu else ""
                )
                self.entries.append(
                    (
                        (0,),
                        sparse_nonbonded_values,
                        (tgt, 1, params, reach),
                        True,
                        reach,
                    )
                )
                self._entry_weights.append((1.0,))
            elif cname in ("LJLK", "Elec"):
                is_el = cname == "Elec"
                reach = float(term["cutoff"])
                params = (
                    (
                        *rot_common,
                        dec(p[0], "i32"),
                        dec(p[1]),
                        *dec.many(p, (2, 4), "i32"),
                        dec.pad(p[5], ports, -1),
                        dec(p[8], "i32"),
                        dec(p[3], "f32"),
                        *dec.many(p, (6, 7), "i32"),
                        dec(p[9], "f32"),
                    )
                    if is_el
                    else (
                        *rot_common,
                        dec(p[0], "i32"),
                        dec(p[1]),
                        *dec.many(p, (2, 6), "i32"),
                        dec.pad(p[7], ports, -1),
                        *dec.many(p, (9, 5, 8), "i32"),
                        *dec.many(p, (10, 11), "f32"),
                    )
                )
                tgt = (
                    ("tmol_rotamer_elec" + ("_precise" if self.is_gpu else ""))
                    if is_el
                    else "tmol_rotamer_ljlk"
                )
                self.entries.append(
                    (
                        sel,
                        sparse_nonbonded_values,
                        (tgt, 1 if is_el else 3, params, reach),
                        True,
                        reach,
                    )
                )
                self._entry_weights.append(tw)
            elif cname == "LKBall":
                reach = float(term["cutoff"])
                params = (
                    c[0],
                    c[5],
                    c[4],
                    c[3],
                    c[10],
                    *dec.many(p, (0, 1, 2), "i32"),
                    dec.pad(p[3], ports, -1),
                    *dec.many(p, (4, 5, 6, 15, *range(7, 15)), "i32"),
                    *dec.many(p, (16, 17, 18, 19), "f32"),
                    dec(p[20], "i32"),
                    dec(p[21]),
                    *dec.many(p, (26, 22, 23, 24), "i32"),
                    *dec.many(p, (25, 27), "f32"),
                    c[6],
                    c[11],
                )
                self.entries.append(
                    (
                        sel,
                        sparse_lk_ball_values,
                        ("tmol_rotamer_lk_ball", 4, params, reach),
                        True,
                        reach,
                    )
                )
                self._entry_weights.append(tw)
            elif cname == "HBond":
                reach = float(term["cutoff"])
                params = (
                    c[0],
                    c[10],
                    c[3],
                    c[4],
                    c[5],
                    *dec.many(p, (0, 1), "i32"),
                    dec(p[2]),
                    *dec.many(p, (3, 4), "i32"),
                    dec.pad(p[5], ports, -1),
                    *dec.many(p, (6, 7, 8, 17, 9, *range(10, 17)), "i32"),
                    dec(p[18], "f32"),
                    dec(p[19], "poly"),
                    dec(p[20], "f32"),
                    dec(p[22], "i32"),
                    c[6],
                )
                self.entries.append(
                    (
                        sel,
                        sparse_hbond_values,
                        ("tmol_rotamer_hbond", 1, params, reach),
                        True,
                        reach,
                    )
                )
                self._entry_weights.append(tw)
            elif cname in ("CartBonded", "GenBonded"):
                conns_d = dec(p[0], "i32")
                if bonded_cand is None:
                    bonded_cand = dlpack_rotamer_candidates(
                        2, (c[4], c[5], c[6], c[9], c[11], conns_d, c[10]), n_outputs=2
                    )
                owners, indices = bonded_cand
                is_cart = cname == "CartBonded"
                tail_b = [
                    (
                        dec.pad(r_b, ports, 0)
                        if (not is_cart and i_b in (5, 6))
                        else dec.auto((r_b,))[0]
                    )
                    for i_b, r_b in enumerate(p[2:])
                ]
                params = (
                    c[0],
                    c[4],
                    c[5],
                    conns_d,
                    dec.pad(p[1], ports, -1),
                    *tail_b,
                    c[6],
                    owners,
                )
                tgt = "tmol_rotamer_cartbonded" if is_cart else "tmol_rotamer_genbonded"
                self.entries.append(
                    (
                        sel,
                        sparse_bonded_scores,
                        ((tgt, 5 if is_cart else 1, params, 0.0), indices),
                        False,
                        0.0,
                    )
                )
                self._entry_weights.append(tw)
            elif cname == "BackboneTorsion":
                conns_d = dec(p[1], "i32")
                _, indices = dlpack_rotamer_candidates(
                    3,
                    (c[9], c[3], conns_d, dec(p[8], "i32"), c[10], c[11]),
                    n_outputs=2,
                )
                params = (
                    *rot_head,
                    conns_d,
                    dec.pad(p[2], ports, -1),
                    *dec.auto(p[3:13]),
                    c[4],
                    c[6],
                    c[11],
                )
                tgt = "tmol_rotamer_backbone" + ("_precise" if self.is_gpu else "")
                self.entries.append(
                    (
                        sel,
                        sparse_bonded_scores,
                        ((tgt, 2, params, 0.0), indices),
                        False,
                        0.0,
                    )
                )
                self._entry_weights.append(tw)
            elif cname == "Dunbrack":
                params = (
                    *rot_head,
                    dec(p[0], "i32"),
                    dec.pad(p[1], ports, -1),
                    *dec.auto(p[2:32]),
                    c[5],
                    c[4],
                    c[6],
                )
                self.entries.append(
                    (
                        sel,
                        sparse_dunbrack_scores,
                        RotamerDunbrackState(params, c[5], self.is_gpu),
                        False,
                        0.0,
                    )
                )
                self._entry_weights.append(tw)
            elif cname in ("Disulfide", "MetalCoordination"):
                conn_st = _bind_rotamer_connection(
                    cname, p, c, c_refs, rot_head, ports, n_rot_atoms, dec
                )
                self.entries.append(
                    (sel, sparse_connection_scores, conn_st, False, 0.0)
                )
                self._entry_weights.append(tw)
            elif cname == "NaTorsion":
                if not bool(dec.raw(p[0])):
                    continue
                na_p = (
                    dec(p[32], "i64_u8"),
                    dec(p[33]),
                    dec(p[34], "i64_u8"),
                    dec(p[36]),
                    dec(p[37], "i64_u8"),
                    dec(p[38]),
                    dec(p[39], "i64_u8"),
                    *dec.many(p, (*range(15, 27), 29, 30, 31), "f32"),
                )
                attrs_na = (
                    ("pucker_temperature", float(dec(p[27]))),
                    ("bin_blend_sdev", float(dec(p[28]))),
                )
                self.entries.append(
                    (sel, sparse_na_torsion_scores, (na_p, attrs_na, c[5]), False, 0.0)
                )
                self._entry_weights.append(tw)
            elif cname == "Ref":
                per_type = np.asarray(dec.raw(p[2]), dtype=np.float32)
                bti_r = np.asarray(dec.raw(c_refs[6]), dtype=np.int32)
                pose_r = np.asarray(dec.raw(c_refs[5]), dtype=np.int32)
                ids = np.arange(bti_r.shape[0], dtype=np.int32)
                self.entries.append(
                    (
                        sel,
                        _reference,
                        jax.device_put(
                            (per_type[bti_r], np.stack((pose_r, ids, ids))), dev
                        ),
                        False,
                        0.0,
                    )
                )
                self._entry_weights.append(tw)
            else:
                raise ValueError(f"Unsupported rotamer term in plan: {cname}")

        raw_reaches = tuple(dict.fromkeys(e[4] for e in self.entries if e[3]))
        if self.is_gpu and len(raw_reaches) > 1:
            self._reaches = (max(raw_reaches),)
            self._cand_slots = tuple(0 if e[3] else None for e in self.entries)
        else:
            self._reaches = raw_reaches
            self._cand_slots = tuple(
                self._reaches.index(e[4]) if e[3] else None for e in self.entries
            )

    def forward_sparse_entries(
        self, rot_coords: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        if (
            self._reaches
            and self._sphere_inputs is not None
            and self._pair_static is not None
        ):
            spheres, sites = dlpack_rotamer_candidates(
                0, (rot_coords, *self._sphere_inputs), n_outputs=2
            )
            first_bt, n_rots_b, rot_off_b, grp_b = self._pair_static
            candidates = dlpack_rotamer_candidates(
                1,
                (sites, first_bt, n_rots_b, rot_off_b, spheres, grp_b),
                n_outputs=len(self._reaches),
                iattrs=(0, self._n_candidates, len(self._reaches)),
                fattrs=self._reaches,
            )
        else:
            candidates = ()

        all_values: list[jax.Array] = []
        all_indices: list[jax.Array] = []
        merged_slots: dict[int, int] = {}
        for (selected, evaluate, state, _, _), w_host, cslot in zip(
            self.entries, self._entry_weights, self._cand_slots, strict=True
        ):
            cand = None if cslot is None else candidates[cslot]
            vals, ids = _eval_entry_raw_eager(
                rot_coords, evaluate, state, cand, diag_cache=self._diag_cache
            )
            if (slot := merged_slots.get(id(ids))) is not None:
                all_values[slot] = dlpack_combine_channels(
                    vals, selected, w_host, accum=all_values[slot]
                )
            else:
                merged_slots[id(ids)] = len(all_values)
                all_values.append(dlpack_combine_channels(vals, selected, w_host))
                all_indices.append(ids)

        if not all_values:
            return (
                jax.device_put(np.zeros((3, 0), dtype=np.int32), self.device),
                jax.device_put(np.zeros((0,), dtype=np.float32), self.device),
            )
        if len(all_values) == 1:
            return all_indices[0], all_values[0]
        return jnp.concatenate(all_indices, axis=1), jnp.concatenate(all_values, axis=0)


class _JaxBoundOptH:
    def __init__(
        self, pk_state: dict[str, Any], parameters: ScoringTensorParameters
    ) -> None:
        self.device = dev = parameters.device
        self.plat = _device_platform(dev)
        self.chunk_size = interaction_graph_chunk_size(self.plat)
        self.conformers = _JaxOptHConformerPlan(pk_state["conformers"], dev)
        self.scorer = _JaxRotamerScorer(
            pk_state["scoring"], parameters, self.conformers.n_total
        )

        rot_idx, topo = pk_state["conformers"]["rotamer_indices"], pk_state["topology"]
        self._rot_np = {
            k: np.asarray(rot_idx[k])
            for k in (
                "n_rots_for_pose",
                "rot_offset_for_pose",
                "n_rots_for_block",
                "rot_offset_for_block",
                "pose_for_rot",
                "block_ind_for_rot",
                "coord_offset_for_rot",
            )
        }
        ret = precompute_static_retained_ig(
            self._rot_np["n_rots_for_block"],
            self._rot_np["rot_offset_for_block"],
            self._rot_np["rot_offset_for_pose"],
            self._rot_np["pose_for_rot"],
            self._rot_np["block_ind_for_rot"],
            np.asarray(topo["block_types"], dtype=np.int64),
        )
        self._ret_np = ret
        self._has_molten_blocks = bool(ret["has_molten"])
        self._max_n_rots = int(ret["max_n_rotamers_per_pose"])

        self._coord_off_np = self._rot_np["coord_offset_for_rot"].astype(np.int64)
        self._p_atom_np = np.asarray(topo["pose_for_atom"], dtype=np.int64)
        self._b_atom_np = np.asarray(topo["block_for_atom"], dtype=np.int64)
        self._a_in_b_np = np.asarray(topo["atom_in_block"], dtype=np.int64)
        self._destination_dev = jax.device_put(
            check_int32(topo["destination"], "OptH destination exceeds int32"), dev
        )
        self._n_pose_atoms = int(
            self.conformers.coordinate_shape[0] * self.conformers.coordinate_shape[1]
        )

        self._ig_prefix: tuple[jax.Array, ...] = ()
        self._ig_static_tail: tuple[jax.Array, ...] = ()
        self._anneal_prefix: tuple[jax.Array, ...] = ()
        if self._has_molten_blocks:
            self._ig_prefix = jax.device_put(
                tuple(
                    self._rot_np[k].astype(np.int32)
                    for k in (
                        "n_rots_for_pose",
                        "rot_offset_for_pose",
                        "n_rots_for_block",
                        "rot_offset_for_block",
                        "pose_for_rot",
                        "block_ind_for_rot",
                    )
                ),
                dev,
            )
            self._ig_static_tail = jax.device_put(
                (
                    ret["block_rotamer_counts"].astype(np.int32),
                    ret["block_rotamer_offsets"].astype(np.int32),
                    ret["block_for_rotamer"].astype(np.int32),
                    encode_i64(ret["fixed"]),
                    encode_i64(ret["old_to_new_rot"]),
                    encode_i64(ret["keep_rotamer"]),
                    encode_i64(ret["orig_block_to_molten"]),
                ),
                dev,
            )
            self._anneal_prefix = jax.device_put(
                tuple(
                    ret[k].astype(np.int32)
                    for k in (
                        "block_pose_counts",
                        "rotamer_pose_counts",
                        "rotamer_pose_offsets",
                        "block_rotamer_counts",
                        "block_rotamer_offsets",
                        "block_for_rotamer",
                    )
                ),
                dev,
            )

    @property
    def _owned_static_gpu_bytes(self) -> int:
        if self.device.platform != "gpu":
            return 0
        return sum(
            int(t.nbytes)
            for grp in (self._ig_prefix, self._ig_static_tail, self._anneal_prefix)
            for t in grp
        )

    def _scatter_chosen(
        self, rot_coords: jax.Array, top_assign_np: np.ndarray
    ) -> jax.Array:
        ret = self._ret_np
        bc = (
            top_assign_np[ret["real_molten_pose_idx"], ret["real_molten_slot_idx"]]
            + ret["real_molten_offsets"]
        )
        chosen = ret["fixed"].copy()
        chosen[ret["molten_pose_idx"], ret["molten_block_idx"]] = ret[
            "inverse_rotamers"
        ][bc]
        src_np = (
            self._coord_off_np[chosen[self._p_atom_np, self._b_atom_np]]
            + self._a_in_b_np
        ).astype(np.int32)
        gathered = dlpack_gather_rows(rot_coords, jax.device_put(src_np, self.device))
        return dlpack_scatter_rows(
            gathered, self._destination_dev, self._n_pose_atoms
        ).reshape(self.conformers.coordinate_shape)

    def __call__(
        self, coords: jax.Array, *, seed: int, n_anneal_trajectories: int
    ) -> jax.Array:
        if not self._has_molten_blocks:
            if (
                tuple(coords.shape) != self.conformers.coordinate_shape
                or coords.dtype != jnp.float32
                or coords.device != self.device
            ):
                raise ValueError(
                    "Tensor OptH requires its prepared float32 coordinate layout"
                )
            return coords
        n_traj = validate_anneal_trajectories(n_anneal_trajectories)
        u64_seed = int(seed) & ((1 << 64) - 1)
        rot_coords = self.conformers.build_coords(coords)
        inds, vals = self.scorer.forward_sparse_entries(rot_coords)
        _, e1b, nb_row, nb_blk, nb_ch_off, ch_off, e2b = dlpack_build_ig(
            (*self._ig_prefix, inds, vals, *self._ig_static_tail),
            bump_check=False,
            chunk_size=self.chunk_size,
        )
        anneal_args = (
            *self._anneal_prefix,
            nb_row,
            nb_blk,
            nb_ch_off,
            ch_off,
            e1b,
            e2b,
        )
        if self.plat == "cpu":
            words = np.random.RandomState(u64_seed & 0xFFFFFFFF).randint(
                0, 1 << 32, 2, dtype=np.uint64
            )
            _, assign = anneal_cpu(
                *anneal_args,
                chunk_size=self.chunk_size,
                seed=(int(words[0]) << 32) | int(words[1]),
                n_trajectories=n_traj,
            )
        else:
            p_seeds = jax.device_put(cuda_phase_seeds(u64_seed, 0), self.device)
            _, assign = dlpack_anneal(
                (*anneal_args, p_seeds),
                platform="cuda",
                chunk_size=self.chunk_size,
                max_rotamers=self._max_n_rots,
                n_trajectories=n_traj,
            )
        return self._scatter_chosen(rot_coords, np.asarray(assign[:, 0, :], np.int64))


def _batch_static_pack_jax(
    opths: Sequence[_JaxBoundOptH], device: jax.Device
) -> tuple[Any, ...]:
    cache_key = (str(device), *(id(o) for o in opths))
    with _BATCH_CACHE_LOCK:
        if (hit := _BATCH_STATIC_CACHE.get(cache_key)) is not None:
            _BATCH_STATIC_CACHE.move_to_end(cache_key)
            return hit

    m = pack_batch_static_ig_numpy(
        [o._rot_np for o in opths], [o._ret_np for o in opths]
    )
    ig_prefix = jax.device_put(
        tuple(
            m[k].astype(np.int32)
            for k in (
                "n_rots_pose",
                "rot_off_pose",
                "n_rots_blk",
                "rot_off_blk",
                "pose_for_rot",
                "blk_for_rot",
            )
        ),
        device,
    )
    ig_static_tail = jax.device_put(
        (
            m["n_bc_mb"].astype(np.int32),
            m["bc_off_mb"].astype(np.int32),
            m["mb_for_rot"].astype(np.int32),
            encode_i64(m["fixed"]),
            encode_i64(m["o2n"]),
            encode_i64(m["keep_rot"]),
            encode_i64(m["o2m"]),
        ),
        device,
    )
    anneal_prefix = jax.device_put(
        tuple(
            m[k].astype(np.int32)
            for k in (
                "n_mb_pose",
                "n_bc_pose",
                "bc_off_pose",
                "n_bc_mb",
                "bc_off_mb",
                "mb_for_rot",
            )
        ),
        device,
    )
    shifts = tuple(
        jax.device_put(m["ind_shifts"][i], device) for i in range(len(opths))
    )
    packed = (
        ig_prefix,
        ig_static_tail,
        anneal_prefix,
        shifts,
        int(m["max_rots_pose"]),
        m["mb_widths"],
    )
    with _BATCH_CACHE_LOCK:
        _BATCH_STATIC_CACHE[cache_key] = packed
        while len(_BATCH_STATIC_CACHE) > 256:
            _BATCH_STATIC_CACHE.popitem(last=False)
    return packed


def _run_batch_opth_jax(
    opths: Sequence[_JaxBoundOptH | None],
    coords_list: list[jax.Array],
    h_copies: Sequence[tuple[jax.Array, jax.Array, jax.Array, int] | None],
    seeds: Sequence[int],
    n_anneal_trajectories: int,
) -> None:
    molten_idx = [
        i for i, o in enumerate(opths) if o is not None and o._has_molten_blocks
    ]
    if not molten_idx:
        return
    first_o = opths[molten_idx[0]]
    assert first_o is not None
    if len(molten_idx) == 1 or first_o.plat != "cuda":
        for idx in molten_idx:
            o = opths[idx]
            assert o is not None
            pk = o(
                coords_list[idx],
                seed=seeds[idx],
                n_anneal_trajectories=n_anneal_trajectories,
            )
            if (hc := h_copies[idx]) is not None:
                s_off, d_off, p_off, n_rows = hc
                coords_list[idx] = copy_conformer_rows(
                    coords_list[idx][0], pk[0], s_off, d_off, p_off, n_rows=n_rows
                )[None, :, :]
        return

    active = [opths[i] for i in molten_idx]  # type: ignore[misc]
    rot_coords_list, inds_list, vals_list = [], [], []
    for o, idx in zip(active, molten_idx, strict=True):
        assert o is not None
        rc = o.conformers.build_coords(coords_list[idx])
        ii, vv = o.scorer.forward_sparse_entries(rc)
        rot_coords_list.append(rc)
        inds_list.append(ii)
        vals_list.append(vv)

    ig_prefix, ig_tail, anneal_prefix, shifts, max_rots_pose, mb_widths = (
        _batch_static_pack_jax(active, first_o.device)  # type: ignore[arg-type]
    )
    all_inds = jnp.concatenate(
        [ii + shifts[m] if m > 0 else ii for m, ii in enumerate(inds_list)], axis=1
    )
    all_vals = jnp.concatenate(vals_list, axis=0)
    n_traj = validate_anneal_trajectories(n_anneal_trajectories)

    _, e1b, nb_row, nb_blk, nb_ch_off, ch_off, e2b = dlpack_build_ig(
        (*ig_prefix, all_inds, all_vals, *ig_tail),
        bump_check=False,
        chunk_size=first_o.chunk_size,
    )
    seed_rows = np.stack(
        [cuda_phase_seeds(int(seeds[i]) & ((1 << 64) - 1), 0) for i in molten_idx],
        axis=0,
    )
    p_seeds = jax.device_put(np.ascontiguousarray(seed_rows), first_o.device)
    _, assign = dlpack_anneal(
        (*anneal_prefix, nb_row, nb_blk, nb_ch_off, ch_off, e1b, e2b, p_seeds),
        platform="cuda",
        chunk_size=first_o.chunk_size,
        max_rotamers=max_rots_pose,
        n_trajectories=n_traj,
    )
    assign_np = np.asarray(assign[:, 0, :], dtype=np.int64)
    for m, idx in enumerate(molten_idx):
        o = active[m]
        assert o is not None
        pk = o._scatter_chosen(rot_coords_list[m], assign_np[m : m + 1, : mb_widths[m]])
        if (hc := h_copies[idx]) is not None:
            s_off, d_off, p_off, n_rows = hc
            coords_list[idx] = copy_conformer_rows(
                coords_list[idx][0], pk[0], s_off, d_off, p_off, n_rows=n_rows
            )[None, :, :]


_POSE_FFI_TARGET = {
    "LJLK": "tmol_ljlk",
    "Elec": "tmol_elec",
    "LKBall": "tmol_lk_ball",
    "HBond": "tmol_hbond",
    "CartBonded": "tmol_cartbonded",
    "Dunbrack": "tmol_dunbrack",
    "GenBonded": "tmol_genbonded",
    "BackboneTorsion": "tmol_backbone_torsion",
    "Disulfide": "tmol_disulfide",
    "MetalCoordination": "tmol_metal_coordination",
    "NaTorsion": "tmol_na_torsion",
}


def _eval_single_pose_term_jax(  # noqa: C901
    term: dict[str, Any],
    coords: jax.Array,
    dec: _RefDecoder,
    *,
    is_gpu: bool,
    shared_nb: jax.Array | None = None,
) -> list[jax.Array]:
    n_st = _term_lanes(term)
    if term.get("zero"):
        z = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
        return [z for _ in range(n_st)]
    cname, cp, p = term["name"], term["common"], term["arguments"]
    if cname in _POSE_FFI_TARGET:
        register(_POSE_FFI_TARGET[cname])
    pose_args = dec.many(cp, (0, 2, 3), "i32")
    ports = (
        int(dec.raw(p[1]).shape[3])
        if cname in ("LJLK", "Elec")
        else (
            int(dec.raw(p[1]).shape[2])
            if cname in ("BackboneTorsion", "Disulfide")
            else (
                int(dec.raw(p[0]).shape[2]) if cname not in ("Ref", "NaTorsion") else 0
            )
        )
    )
    fm = dec.fmode
    if cname in ("LJLK", "Elec"):
        is_el = cname == "Elec"
        topo_nb = (*dec.many(cp, (0, 2, 4, 5, 3), "i32"), dec(p[0], "i32"), dec(p[1]))
        chem = (
            (
                *dec.many(p, (2, 4), "i32"),
                dec.pad(p[5], ports, -1),
                dec(p[8], "i32"),
                dec(p[3], fm),
                *dec.many(p, (6, 7), "i32"),
                dec(p[9], fm),
            )
            if is_el
            else (
                *dec.many(p, (2, 6), "i32"),
                dec.pad(p[7], ports, -1),
                *dec.many(p, (9, 5, 8), "i32"),
                *dec.many(p, (10, 11), fm),
            )
        )
        cls_nb = ElecEnergyTerm if is_el else LJLKEnergyTerm
        st_i = IndependentNonbondedState(
            "tmol_elec" if is_el else "tmol_ljlk",
            1 if is_el else 3,
            (*topo_nb, *chem),
            float(term["cutoff"]),
            (not is_el) and is_gpu,
        )
        return list(cls_nb.evaluate(st_i, coords, neighbors=shared_nb).values())
    if cname == "LKBall":
        lk_p = (
            *dec.many(cp, (0, 5, 4, 3, 2), "i32"),
            *dec.many(p, (0, 1, 2), "i32"),
            dec.pad(p[3], ports, -1),
            *dec.many(p, (4, 5, 6, 15, *range(7, 15)), "i32"),
            *dec.many(p, (16, 17, 18, 19), fm),
            dec(p[20], "i32"),
            dec(p[21]),
            *dec.many(p, (26, 22, 23, 24), "i32"),
            *dec.many(p, (25, 27), fm),
        )
        return list(
            LKBallEnergyTerm.evaluate(
                (lk_p, float(term["cutoff"]), is_gpu), coords, neighbors=shared_nb
            ).values()
        )
    if cname == "HBond":
        hb_p = (
            *dec.many(cp, (0, 2, 3, 4, 5), "i32"),
            *dec.many(p, (0, 1), "i32"),
            dec(p[2]),
            *dec.many(p, (3, 4), "i32"),
            dec.pad(p[5], ports, -1),
            *dec.many(p, (6, 7, 8, 17, 9, *range(10, 17)), "i32"),
            dec(p[18], fm),
            dec(p[19], "poly"),
            dec(p[20], fm),
            dec(p[22], "i32"),
        )
        return list(
            HBondEnergyTerm.evaluate(
                PreciseTermState(hb_p, is_gpu), coords, neighbors=shared_nb
            ).values()
        )
    if cname in ("CartBonded", "Dunbrack"):
        end_i = 17 if cname == "CartBonded" else 32
        cls_b = CartBondedEnergyTerm if cname == "CartBonded" else DunbrackEnergyTerm
        bp = (
            *pose_args,
            dec(p[0], "i32"),
            dec.pad(p[1], ports, -1),
            *dec.auto(p[2:end_i]),
        )
        return list(cls_b.evaluate(PreciseTermState(bp, is_gpu), coords).values())
    if cname == "GenBonded":
        gb_t = [
            dec.pad(r, ports, 0) if i_g in (5, 6) else dec.auto((r,))[0]
            for i_g, r in enumerate(p[2:15])
        ]
        gb_p = (*pose_args, dec(p[0], "i32"), dec.pad(p[1], ports, -1), *gb_t)
        return list(
            GenBondedEnergyTerm.evaluate(
                PreciseTermState(gb_p, is_gpu), coords
            ).values()
        )
    if cname == "BackboneTorsion":
        bb_p = (
            *pose_args,
            dec(p[1], "i32"),
            dec.pad(p[2], ports, -1),
            *dec.auto(p[3:13]),
        )
        return list(
            BackboneTorsionEnergyTerm.evaluate(
                PreciseTermState(bb_p, is_gpu), coords
            ).values()
        )
    if cname == "Disulfide":
        ds_p = (
            *pose_args,
            dec(p[1], "i32"),
            dec(p[2]),
            dec.pad(p[3], ports, -1),
            dec(p[4], fm),
        )
        return list(DisulfideEnergyTerm.evaluate(ds_p, coords).values())
    if cname == "MetalCoordination":
        mt_p = (
            *pose_args,
            dec(p[0], "i32"),
            dec.pad(p[1], ports, -1),
            *dec.auto(p[2:11]),
        )
        return list(MetalCoordinationEnergyTerm.evaluate(mt_p, coords).values())
    if cname == "NaTorsion":
        if not bool(dec.raw(p[0])):
            z = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
            return [z, z]
        na_s = NaTorsionTermState(
            (
                dec(p[1], "i32"),
                dec(p[2]),
                dec(p[3], "i32"),
                dec(p[4]),
                dec(p[5], "i32"),
                dec(p[6]),
                dec(p[7], "i32"),
                *dec.many(p, (*range(15, 27), 29, 30, 31), fm),
            ),
            {
                "pucker_temperature": np.float64(dec(p[27])),
                "bin_blend_sdev": np.float64(dec(p[28])),
            },
        )
        return list(NaTorsionEnergyTerm.evaluate(na_s, coords).values())
    if cname == "Ref":
        return [dec(p[1], fm).reshape(coords.shape[0])]
    raise ValueError(f"Unsupported whole-pose term {cname}")


def _build_jax_plan_operands(
    by_name: Mapping[str, tuple[dict[str, Any], int]],
    term_mask: int,
    has_ref: bool,
    coordinate_shape: tuple[int, int, int],
    score_dtype: jnp.dtype,
    dec: _RefDecoder,
) -> tuple[int, tuple[jax.Array, ...], tuple[int, int]]:
    anchor = next(iter(by_name.values()))[0]
    cp = anchor["common"]
    poses, blocks = coordinate_shape[0], int(dec.raw(cp[3]).shape[1])
    ports = _infer_ports(by_name, dec, get_term=lambda v: v[0])
    conns: jax.Array | None = None
    for k_c, idx_c in (
        ("CartBonded", 0),
        ("Dunbrack", 0),
        ("GenBonded", 0),
        ("BackboneTorsion", 1),
        ("LKBall", 0),
        ("HBond", 0),
    ):
        if k_c in by_name:
            conns = dec(by_name[k_c][0]["arguments"][idx_c], "i32")
            break
    if conns is None:
        conns = jax.device_put(
            np.full((poses, blocks, ports, 2), -1, np.int32), dec.device
        )

    if term_mask & (PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND):
        k_sp, (i_nb, i_bs, i_na) = (
            ("LJLK", (0, 1, 2))
            if (term_mask & PLAN_LJLK_ELEC)
            else (
                ("LKBall", (20, 21, 1)) if "LKBall" in by_name else ("HBond", (1, 2, 3))
            )
        )
        tp = by_name[k_sp][0]["arguments"]
        near_b, bsep, type_na = (
            dec(tp[i_nb], "i32"),
            dec(tp[i_bs]),
            dec(tp[i_na], "i32"),
        )
    else:
        near_b = jax.device_put(np.empty((poses, blocks, 0, 2), np.int32), dec.device)
        bsep = jax.device_put(
            np.empty((poses, blocks, 0, ports, ports), np.int8), dec.device
        )
        type_na = dec(anchor["n_atoms"], "i32")

    coord_off, blk_off, blk_type, blk_ind, pose_ind = dec.many(
        cp, (0, 2, 3, 4, 5), "i32"
    )
    header = [
        coord_off,
        blk_off,
        blk_type,
        conns,
        blk_ind,
        pose_ind,
        near_b,
        bsep,
        type_na,
    ]
    flags, tail, fm = 0, [], dec.fmode
    if has_ref:
        flags |= PLAN_HAS_REF
        ref_arr = np.asarray(
            dec.raw(by_name["Ref"][0]["arguments"][1]), dtype=score_dtype
        ).reshape(poses)
        header.append(jax.device_put(ref_arr, dec.device))
    if term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED):
        flags |= PLAN_HAS_ATOM_PATHS
        sk = "CartBonded" if (term_mask & PLAN_CARTBONDED) else "GenBonded"
        tail.append(dec.pad(by_name[sk][0]["arguments"][1], ports, -1))
    if term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE):
        flags |= PLAN_HAS_DOWNSTREAM
        sd, id_d = (
            ("Dunbrack", 1) if (term_mask & PLAN_DUNBRACK) else ("BackboneTorsion", 2)
        )
        tail.append(dec.pad(by_name[sd][0]["arguments"][id_d], ports, -1))
    if term_mask & PLAN_LJLK_ELEC:
        lj_a, el_a = by_name["LJLK"][0]["arguments"], by_name["Elec"][0]["arguments"]
        tail.extend(
            (
                *dec.many(lj_a, (5, 6), "i32"),
                dec.pad(lj_a[7], ports, -1),
                *dec.many(lj_a, (8, 9), "i32"),
                *dec.many(lj_a, (10, 11), fm),
                dec(el_a[3], fm),
                *dec.many(el_a, (6, 7), "i32"),
                dec(el_a[9], fm),
            )
        )
    if term_mask & PLAN_LK_BALL:
        lk_a = by_name["LKBall"][0]["arguments"]
        tors_1d = [
            jax.device_put(
                np.asarray(dec.raw(lk_a[i]), dtype=score_dtype).reshape(-1), dec.device
            )
            for i in (17, 18, 19)
        ]
        tail.extend(
            (
                dec(lk_a[2], "i32"),
                dec.pad(lk_a[3], ports, -1),
                *dec.many(lk_a, (4, 5, 6, 15, *range(7, 15)), "i32"),
                dec(lk_a[16], fm),
                *tors_1d,
                *dec.many(lk_a, (26, 22, 23, 24), "i32"),
                *dec.many(lk_a, (25, 27), fm),
            )
        )
    if term_mask & PLAN_HBOND:
        hb_a = by_name["HBond"][0]["arguments"]
        tail.extend(
            (
                dec(hb_a[4], "i32"),
                dec.pad(hb_a[5], ports, -1),
                *dec.many(hb_a, (6, 7, 8, 17, 9, *range(10, 17)), "i32"),
                dec(hb_a[18], fm),
                dec(hb_a[19], "poly"),
                dec(hb_a[20], fm),
                dec(hb_a[22], "i32"),
            )
        )
    for bit, key_t, sl in (
        (PLAN_CARTBONDED, "CartBonded", slice(2, 17)),
        (PLAN_DUNBRACK, "Dunbrack", slice(2, 32)),
        (PLAN_BACKBONE, "BackboneTorsion", slice(3, 13)),
    ):
        if term_mask & bit:
            tail.extend(dec.auto(by_name[key_t][0]["arguments"][sl]))
    if term_mask & PLAN_GENBONDED:
        tail.extend(
            dec.pad(r_g, ports, 0) if i_g in (5, 6) else dec.auto((r_g,))[0]
            for i_g, r_g in enumerate(by_name["GenBonded"][0]["arguments"][2:15])
        )

    plan_params = (*header, *tail)
    dun_dih = (
        int(plan_params[plan_dunbrack_dihedrals_index(term_mask, flags)].shape[1])
        if (term_mask & PLAN_DUNBRACK)
        else 0
    )
    ws = whole_pose_plan_workspace_sizes(
        term_mask,
        poses,
        blocks,
        coordinate_shape[1],
        dun_dih,
        score_dtype.itemsize * 8,
        False,
    )
    return flags, plan_params, ws


class _JaxWholePoseScorer:
    """Zero-sync WholePosePlan evaluator with fallback for extra/unweighted terms."""

    def __init__(
        self,
        st: dict[str, Any],
        parameters: ScoringTensorParameters,
        score_dtype: jnp.dtype,
    ) -> None:
        if (
            st.get("schema") != TENSOR_SCORE_SCHEMA
            or st.get("runtime_id") != parameters.runtime_id
            or st.get("kind") != "plan"
            or st.get("rotamers")
        ):
            raise ValueError("Incompatible whole-pose tensor scoring schema")
        self.device = dev = parameters.device
        self._dtype = score_dtype
        self.is_gpu = dev.platform == "gpu"
        fmode = "f64" if score_dtype == jnp.dtype(jnp.float64) else "f32"
        self._dec = dec = _RefDecoder(st["tensors"], parameters, dev, fmode)
        self.coordinate_shape = tuple(int(d) for d in st["coordinate_shape"])

        w_np = np.asarray(dec.raw(st["weights"]), dtype=np.float32).ravel()
        self.weights = jax.device_put(w_np.astype(score_dtype), dev)
        self._raw_terms = list(st["terms"])

        by_name: dict[str, tuple[dict[str, Any], int]] = {}
        self._extra_specs: list[tuple[dict[str, Any], int, int]] = []
        row = 0
        for term in self._raw_terms:
            n_st = _term_lanes(term)
            if not term.get("zero"):
                cname = term["name"]
                if cname in PLAN_SPEC_BY_CLASSNAME and cname not in by_name:
                    by_name[cname] = (term, row)
                else:
                    self._extra_specs.append((term, row, row + n_st))
            row += n_st

        if not ("LJLK" in by_name and "Elec" in by_name):
            for solo in ("LJLK", "Elec"):
                if solo in by_name:
                    t_s, r_s = by_name.pop(solo)
                    self._extra_specs.append((t_s, r_s, r_s + _term_lanes(t_s)))

        term_mask, reaches = 0, []
        if "LJLK" in by_name and "Elec" in by_name:
            term_mask |= PLAN_LJLK_ELEC
            reaches.extend(
                (
                    float(by_name["LJLK"][0]["cutoff"]),
                    float(by_name["Elec"][0]["cutoff"]),
                )
            )
        for spec in PLAN_NON_PAIR_SPECS:
            if spec.torch_classname in by_name:
                term_mask |= spec.bit
                if spec.has_reach:
                    reaches.append(float(by_name[spec.torch_classname][0]["cutoff"]))

        self._has_plan = bin(term_mask).count("1") > 0
        self._term_mask = term_mask
        self._shared_reach = max(reaches) if reaches else 0.0
        if self._has_plan:
            pw_np = np.zeros(PLAN_WEIGHT_COUNT, dtype=np.float32)
            for cname, (_, r0) in by_name.items():
                for off, st_name in enumerate(PLAN_SPEC_BY_CLASSNAME[cname].channels):
                    pw_np[PLAN_WEIGHT_SLOT[st_name]] = w_np[r0 + off]
            self._plan_weights = jax.device_put(pw_np.astype(score_dtype), dev)
            self._base_flags, self._plan_params, self._plan_ws = (
                _build_jax_plan_operands(
                    by_name,
                    term_mask,
                    "Ref" in by_name,
                    self.coordinate_shape,
                    score_dtype,
                    dec,
                )
            )
            self._plan_attrs = {
                "term_mask": np.int64(term_mask),
                "flags": np.int64(self._base_flags),
                "shared_reach": np.float64(self._shared_reach),
                "precise": False,
            }

    @property
    def _local_gpu_bytes(self) -> int:
        return (
            sum(int(a.nbytes) for a in self._dec.lcache.values()) if self.is_gpu else 0
        )

    def _eval_extra(self, coords: jax.Array) -> jax.Array:
        tot = jnp.zeros((coords.shape[0],), dtype=coords.dtype)
        for term, r0, r1 in self._extra_specs:
            tw = self.weights[r0:r1]
            vals = _eval_single_pose_term_jax(
                term, coords, self._dec, is_gpu=self.is_gpu
            )
            for idx, v_c in enumerate(vals):
                tot = tot + v_c * tw[idx]
        return tot

    def _evaluate_channels_jax(
        self, coords: jax.Array, *, apply_weights: bool
    ) -> jax.Array:
        spatial = [
            t
            for t in self._raw_terms
            if not t.get("zero") and t.get("cutoff") is not None
        ]
        shared_nb: jax.Array | None = None
        if spatial:
            anc = spatial[0]
            nb_topo = (
                *self._dec.many(anc["common"], (0, 4, 5, 3), "i32"),
                self._dec(anc["n_atoms"], "i32"),
            )
            shared_nb = pose_block_neighbors(
                coords, nb_topo, max(float(t["cutoff"]) for t in spatial)
            )
        rows: list[jax.Array] = []
        row = 0
        for term in self._raw_terms:
            n_st = _term_lanes(term)
            tw = self.weights[row : row + n_st]
            row += n_st
            vals = _eval_single_pose_term_jax(
                term, coords, self._dec, is_gpu=self.is_gpu, shared_nb=shared_nb
            )
            for idx, v_c in enumerate(vals):
                rows.append(v_c * tw[idx] if apply_weights else v_c)
        return (
            jnp.stack(rows, axis=0)
            if rows
            else jnp.zeros((0, coords.shape[0]), coords.dtype)
        )

    def _total_traced(
        self, coords: jax.Array, *, sum_terms: bool, apply_weights: bool
    ) -> jax.Array:
        if sum_terms and apply_weights and self._has_plan:
            tot = whole_pose_plan_energy(
                coords,
                self._plan_weights,
                self._plan_params,
                term_mask=self._term_mask,
                flags=self._base_flags,
                shared_reach=self._shared_reach,
                precise=False,
            )
            return tot + self._eval_extra(coords) if self._extra_specs else tot
        ch = self._evaluate_channels_jax(coords, apply_weights=apply_weights)
        return jnp.sum(ch, axis=0) if sum_terms else ch

    def eval_eager(
        self,
        live: jax.Array,
        *,
        needs_grad: bool,
        sum_terms: bool,
        apply_weights: bool,
    ) -> tuple[jax.Array, jax.Array | None]:
        if sum_terms and apply_weights and self._has_plan and not self._extra_specs:
            e_spec = jax.ShapeDtypeStruct((live.shape[0],), live.dtype)
            ws_spec = jax.ShapeDtypeStruct((self._plan_ws[int(needs_grad)],), np.uint8)
            if needs_grad:
                g_spec = jax.ShapeDtypeStruct(live.shape, live.dtype)
                return dlpack_call_ffi(
                    "tmol_whole_pose_plan",
                    (live, self._plan_weights, *self._plan_params),
                    (e_spec, g_spec, ws_spec),
                    attrs=self._plan_attrs,
                    keep_outputs=(True, True, False),
                )
            e = dlpack_call_ffi(
                "tmol_whole_pose_plan",
                (live, self._plan_weights, *self._plan_params),
                (e_spec, ws_spec),
                attrs=self._plan_attrs,
                keep_outputs=(True, False),
            )[0]
            return e, None

        if needs_grad and sum_terms:
            e, g = jax.value_and_grad(
                lambda z: self._total_traced(
                    z, sum_terms=True, apply_weights=apply_weights
                ).sum()
            )(live)
            return jnp.atleast_1d(e).reshape((live.shape[0],)), g
        return (
            self._total_traced(live, sum_terms=sum_terms, apply_weights=apply_weights),
            None,
        )

    def __call__(
        self,
        coords: jax.Array,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> jax.Array:
        if isinstance(coords, jax.core.Tracer):
            return self._total_traced(
                coords, sum_terms=sum_terms, apply_weights=apply_weights
            )
        return self.eval_eager(
            coords, needs_grad=False, sum_terms=sum_terms, apply_weights=apply_weights
        )[0]


# ---------------------------------------------------------------------------
# Public EnergyTensorPlan, BoundEnergyTensors, and EnergyTensorStore
# ---------------------------------------------------------------------------


class EnergyTensorPlan:
    """Precompiled fixed-topology completion, ``OptH``, and whole-pose scoring plan."""

    def __init__(
        self,
        state: dict[str, Any],
        *,
        _decoded_bytes: int | None = None,
        _default_device: jax.Device | None = None,
    ) -> None:
        self._state = state
        self._decoded_bytes = _decoded_bytes
        self._default_device = _default_device

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        parameters: ScoringTensorParameters | None = None,
        source_heavy_to_packed: jax.Array | np.ndarray | None = None,
        scorer: Any = None,
        orientation_score: Any = None,
        *,
        optimize_hydrogens: bool = True,
        device: jax.Device | str | None = None,
    ) -> EnergyTensorPlan:
        from tmol_jax.io import pose_stack_from_file

        pose = pose_stack_from_file(
            path, optimize_hydrogens=False, device=resolve_device(device)
        )
        return cls.from_pose(
            pose,
            parameters,
            source_heavy_to_packed,
            scorer,
            orientation_score,
            optimize_hydrogens=optimize_hydrogens,
        )

    @classmethod
    def from_pose(
        cls,
        pose_stack: PoseStack,
        parameters: ScoringTensorParameters | None = None,
        source_heavy_to_packed: jax.Array | np.ndarray | None = None,
        scorer: Any = None,
        orientation_score: Any = None,
        *,
        optimize_hydrogens: bool = True,
    ) -> EnergyTensorPlan:
        from tmol_jax.score._tensor_export import export_jax_pose_plan

        state = export_jax_pose_plan(
            pose_stack,
            parameters,
            source_heavy_to_packed,
            scorer,
            orientation_score,
            optimize_hydrogens=optimize_hydrogens,
        )
        return cls(state, _default_device=pose_stack.coords.device)

    def to(self, device: jax.Device | str) -> EnergyTensorPlan:
        return type(self)(
            self._state,
            _decoded_bytes=self._decoded_bytes,
            _default_device=resolve_device(device),
        )

    def save(self, path: str | Path) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        return write_tensor_record(target, self._state, to_numpy=_jax_to_numpy)

    @staticmethod
    def _verify_header(d: Any, runtime_id: str | None) -> None:
        exp = tensor_runtime_id() if runtime_id is None else str(runtime_id)
        if (
            type(d) is not dict
            or d.get("schema") != TENSOR_PLAN_SCHEMA
            or d.get("runtime_id") != exp
        ):
            raise ValueError("Energy tensor schema or runtime differs")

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
        state, dec_b = read_record_numpy(Path(root), spec=spec, max_bytes=max_bytes)
        cls._verify_header(state, runtime_id)
        return cls(state, _decoded_bytes=dec_b, _default_device=resolve_device(device))

    @classmethod
    def load(
        cls,
        path: str | Path,
        parameters: ScoringTensorParameters | None = None,
        *,
        max_bytes: int = 256 * 2**20,
        dtype: Any = None,
        device: jax.Device | str | None = None,
    ) -> BoundEnergyTensors:
        target = (
            resolve_device(device)
            if device is not None
            else (parameters.device if parameters is not None else resolve_device(None))
        )
        exp = parameters.runtime_id if parameters is not None else tensor_runtime_id()
        plan = cls._load_plan(path, None, exp, max_bytes=max_bytes, device=target)
        if parameters is not None and parameters.device != target:
            parameters = parameters.to(target)
        return plan.bind(parameters, dtype=dtype, device=target)

    def bind(
        self,
        parameters: ScoringTensorParameters | None = None,
        max_cached_opth_entry_bytes: int = 32 * 2**20,
        *,
        dtype: Any = None,
        device: jax.Device | str | None = None,
    ) -> BoundEnergyTensors:
        del max_cached_opth_entry_bytes
        score_dtype = _resolve_jax_score_dtype(dtype)
        st = self._state
        if parameters is None:
            if (inline := st.get("inline_tables")) is None:
                raise ValueError("Plan requires shared ScoringTensorParameters")
            target = (
                resolve_device(device)
                if device is not None
                else (self._default_device or resolve_device(None))
            )
            parameters = ScoringTensorParameters._from_tables(
                st["runtime_id"], inline, target, verify_keys=True
            )
        elif device is not None and parameters.device != resolve_device(device):
            parameters = parameters.to(resolve_device(device))

        self._verify_header(st, parameters.runtime_id)
        target = parameters.device
        leaf = _JaxLeafPlan(st["leaf"], target)
        scorer = _JaxWholePoseScorer(st["scoring"], parameters, score_dtype)
        pk = st["packing"]
        opth = _JaxBoundOptH(pk, parameters) if pk is not None else None
        h_np = np.asarray(st["hydrogen"], dtype=np.int64)
        h_dev = jax.device_put(
            check_int32(h_np, "hydrogen index exceeds int32"), target
        )
        return BoundEnergyTensors(
            leaf,
            opth,
            scorer,
            h_dev,
            h_np=h_np,
            coordinate_shape=scorer.coordinate_shape,
            score_dtype=score_dtype,
            _decoded_bytes=self._decoded_bytes,
        )


class BoundEnergyTensors:
    """Callable fixed-topology completion, ``OptH``, and differentiable JAX scorer."""

    def __init__(
        self,
        leaf: _JaxLeafPlan,
        opth: _JaxBoundOptH | None,
        scorer: _JaxWholePoseScorer,
        hydrogen: jax.Array,
        *,
        h_np: np.ndarray | None = None,
        coordinate_shape: tuple[int, int, int] = (1, 0, 3),
        score_dtype: Any = None,
        _decoded_bytes: int | None = None,
    ) -> None:
        self._leaf = leaf
        self._opth = opth
        self.scorer = scorer
        self._hydrogen = hydrogen
        self._score_dtype = _resolve_jax_score_dtype(score_dtype)
        self._decoded_bytes = _decoded_bytes
        self.source_heavy_to_packed = leaf.source
        self.coordinate_shape = coordinate_shape
        h_host = np.asarray(hydrogen, np.int64) if h_np is None else h_np
        self._h_copy = _compress_row_copy_plan(h_host, h_host, leaf.device)

    @property
    def n_heavy(self) -> int:
        return self._leaf.n_heavy

    def heavy_coords(self, pose_stack: PoseStack | jax.Array) -> jax.Array:
        if isinstance(pose_stack, PoseStack):
            if pose_stack.coords.shape[:2] != self.coordinate_shape[:2]:
                raise ValueError("PoseStack layout differs from the prepared plan")
            raw = pose_stack.coords[0, self.source_heavy_to_packed]
        else:
            raw = pose_stack
        h = jnp.squeeze(raw, axis=0) if raw.ndim == 3 and raw.shape[0] == 1 else raw
        if (
            h.ndim != 2
            or h.shape != (self.n_heavy, 3)
            or (
                not isinstance(h, jax.core.Tracer)
                and h.device != self.source_heavy_to_packed.device
            )
            or h.dtype not in (jnp.float32, jnp.float64)
        ):
            raise ValueError(
                "heavy_coords must have shape [n_heavy, 3] on the bound device"
            )
        return h

    _normalize_heavy = heavy_coords

    def _owned_gpu_bytes(self) -> int:
        if self.source_heavy_to_packed.device.platform != "gpu":
            return 0
        return (
            (self._decoded_bytes or 0)
            + self.scorer._local_gpu_bytes
            + (self._opth._owned_static_gpu_bytes if self._opth is not None else 0)
        )

    def fork(self) -> BoundEnergyTensors:
        return self

    def complete(self, heavy_coords: jax.Array) -> jax.Array:
        h = self.heavy_coords(heavy_coords)
        if isinstance(h, jax.core.Tracer):
            raise TypeError("complete requires eager heavy_coords")
        return self._leaf(h.astype(jnp.float32))

    def optimize_hydrogens(self, coords: jax.Array, seed: int = 0) -> jax.Array:
        if (
            isinstance(coords, jax.core.Tracer)
            or tuple(coords.shape) != self.coordinate_shape
            or coords.device != self.source_heavy_to_packed.device
            or coords.dtype != jnp.float32
        ):
            raise ValueError("OptH coordinates differ from the prepared layout")
        if self._opth is None:
            if not dlpack_all_finite(coords.reshape(-1, 3)):
                raise ValueError("OptH coordinates differ from the prepared layout")
            return coords
        packed = self._opth(
            coords, seed=seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
        )
        res = (
            copy_conformer_rows(
                coords[0], packed[0], *self._h_copy[:3], n_rows=self._h_copy[3]
            )[None, :, :]
            if self._h_copy is not None
            else coords
        )
        if not (
            dlpack_all_finite(coords.reshape(-1, 3))
            and dlpack_all_finite(res.reshape(-1, 3))
        ):
            raise ValueError("Nonfinite coordinates in tensor OptH")
        return res

    def _prepare_live(self, heavy_eager: jax.Array, seed: int) -> jax.Array:
        comp = self._leaf(heavy_eager.astype(jnp.float32), _check_finite=False)
        if self._opth is not None:
            pk = self._opth(
                comp, seed=seed, n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES
            )
            if self._h_copy is not None:
                comp = copy_conformer_rows(
                    comp[0], pk[0], *self._h_copy[:3], n_rows=self._h_copy[3]
                )[None, :, :]
        live = comp.astype(self._score_dtype)
        if (hc := self._leaf._heavy_copy) is not None:
            live = copy_conformer_rows(
                live[0], heavy_eager.astype(self._score_dtype), *hc[:3], n_rows=hc[3]
            )[None, :, :]
        return live

    def _score_pose_unchecked(
        self,
        heavy: jax.Array,
        seed: int,
        *,
        needs_grad: bool,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> tuple[jax.Array, jax.Array | None]:
        live = self._prepare_live(heavy, seed)
        e, g_full = self.scorer.eval_eager(
            live,
            needs_grad=needs_grad,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )
        g_heavy = (
            dlpack_gather_rows(g_full[0], self.source_heavy_to_packed)
            if g_full is not None
            else None
        )
        return e, g_heavy

    def score(
        self,
        heavy_coords: jax.Array,
        seed: int = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> jax.Array:
        h = self.heavy_coords(heavy_coords)
        if isinstance(jax.lax.stop_gradient(h), jax.core.Tracer):
            raise TypeError(
                "EnergyTensorPlan.score requires eager coordinates (jax.grad and "
                "jax.value_and_grad work eagerly without jax.jit)"
            )
        s_int = int(seed)
        if not sum_terms:
            if not dlpack_all_finite(h):
                raise ValueError("Nonfinite coordinates in tensor score")
            e, _ = self._score_pose_unchecked(
                h, s_int, needs_grad=False, sum_terms=False, apply_weights=apply_weights
            )
            if not dlpack_all_finite(e.reshape(-1, 1)):
                raise ValueError("Nonfinite energy in tensor score")
            return e

        in_dt = h.dtype

        @jax.custom_vjp
        def _eval(x: jax.Array) -> jax.Array:
            if not dlpack_all_finite(x):
                raise ValueError("Nonfinite coordinates in tensor score")
            e, _ = self._score_pose_unchecked(
                x, s_int, needs_grad=False, sum_terms=True, apply_weights=apply_weights
            )
            if not dlpack_all_finite(e.reshape(-1, 1)):
                raise ValueError("Nonfinite energy in tensor score")
            return e

        def _fwd(x: jax.Array):
            if not dlpack_all_finite(x):
                raise ValueError("Nonfinite coordinates in tensor score")
            e, g = self._score_pose_unchecked(
                x, s_int, needs_grad=True, sum_terms=True, apply_weights=apply_weights
            )
            assert g is not None
            if not (dlpack_all_finite(e.reshape(-1, 1)) and dlpack_all_finite(g)):
                raise ValueError(
                    "Nonfinite coordinates, energy, or gradient in tensor score"
                )
            return e, g

        def _bwd(g: jax.Array, g_out: jax.Array):
            return ((g * g_out.astype(g.dtype).reshape(())).astype(in_dt),)

        _eval.defvjp(_fwd, _bwd)
        return _eval(h)

    __call__ = score


def _merge_parameter_shards_jax(
    root: Path, expected_rid: str
) -> ScoringTensorParameters:
    sdir = root / "parameter_shards"
    roots = [p for p in (root / "parameters.bin",) if p.is_file()]
    shards = roots + (sorted(sdir.glob("parameters*.bin")) if sdir.is_dir() else [])
    if not shards:
        raise FileNotFoundError(f"No parameters.bin shards found under {root}")
    merged = ScoringTensorParameters(expected_rid)
    for sf in shards:
        loaded = ScoringTensorParameters.load(sf, expected_rid, device="cpu")
        merged._host_tables.update(loaded._host_tables)
    return merged


class _EnergyTensorStoreWriter(BaseEnergyTensorStoreWriter):
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    def _load_existing_shard_params(self) -> None:
        if self._shard_param_path.is_file():
            loaded = ScoringTensorParameters.load(
                self._shard_param_path, self.runtime_id, device="cpu"
            )
            self.parameters._host_tables.update(loaded._host_tables)

    def _param_table_count(self) -> int:
        return len(self.parameters._host_tables)

    def _resolve_device(self, device: Any) -> jax.Device:
        return resolve_device(device)

    def _pose_from_file(self, path: str | Path, device: Any) -> Any:
        from tmol_jax.io import pose_stack_from_file

        return pose_stack_from_file(
            path, optimize_hydrogens=False, device=resolve_device(device)
        )


class EnergyTensorStore(BaseEnergyTensorStore):
    """Dataset-scale precompiled energy store with JAX device LRU and async prefetch."""

    _writer_cls = _EnergyTensorStoreWriter
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_gpu_bytes: int = 512 * 2**20,
        max_batch_bytes: int = 512 * 2**20,
        max_parameter_bytes: int = 512 * 2**20,
        prefetch_workers: int = 4,
        cuda_streams: int = 4,
        runtime_id: str | None = None,
        dtype: Any = None,
        device: jax.Device | str | None = None,
    ) -> None:
        if any(
            type(b) is not int or b < 1
            for b in (max_batch_bytes, max_parameter_bytes, cuda_streams)
        ):
            raise ValueError("Byte budgets and cuda_streams must be positive integers")
        if any(
            type(n) is not int or n < 0
            for n in (max_cached_gpu_bytes, prefetch_workers)
        ):
            raise ValueError("max_cached_gpu_bytes and prefetch_workers must be >= 0")
        score_dtype = _resolve_jax_score_dtype(dtype)
        self._init_store_common(
            root,
            max_cached_gpu_bytes=max_cached_gpu_bytes,
            max_batch_bytes=max_batch_bytes,
            max_parameter_bytes=max_parameter_bytes,
            prefetch_workers=prefetch_workers,
            cuda_streams=cuda_streams,
            runtime_id=runtime_id,
            score_dtype=score_dtype,
            target_dev=resolve_device(device),
        )

    def _is_gpu_device(self) -> bool:
        return self.device.platform == "gpu"

    @classmethod
    def _merge_parameter_shards(
        cls, root: Path, expected_rid: str
    ) -> ScoringTensorParameters:
        return _merge_parameter_shards_jax(root, expected_rid)

    @classmethod
    def _resolve_cls_device(cls, device: Any) -> jax.Device:
        return resolve_device(device)

    @classmethod
    def _default_bound_dtype(cls, sample: Any) -> jnp.dtype:
        return getattr(sample, "_score_dtype", _resolve_jax_score_dtype(None))

    def _load_parameters(
        self,
        ppath: Path,
        expected_rid: str,
        target_dev: jax.Device,
        max_parameter_bytes: int,
        score_dtype: jnp.dtype,
    ) -> ScoringTensorParameters:
        del score_dtype
        return ScoringTensorParameters.load(
            ppath,
            expected_rid,
            max_bytes=max_parameter_bytes,
            device=target_dev,
            _verify_keys=False,
        )

    def _load_plan_worker(self, key: str) -> tuple[EnergyTensorPlan, None]:
        row = self.rows[key]
        plan = EnergyTensorPlan._load_plan(
            self._record_dir(key, row),
            row["record"],
            self.runtime_id,
            max_bytes=self.max_batch_bytes,
            device=self.device,
        )
        return plan, None

    def score_batch(  # noqa: C901
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[jax.Array] | jax.Array,
        seed: int | Sequence[int] = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> jax.Array:
        key_list, coord_items, seeds, is_padded = self._unpack_batch_inputs(
            keys,
            heavy_coords,
            seed,
            is_padded_array=isinstance(heavy_coords, (jax.Array, jax.core.Tracer)),
        )
        unique = tuple(dict.fromkeys(key_list))
        staged = self.acquire_batch(unique)
        bounds = [staged[k] for k in key_list]
        heavies = tuple(
            b._normalize_heavy(c[: b.n_heavy] if is_padded else c)
            for b, c in zip(bounds, coord_items, strict=True)
        )
        if any(isinstance(jax.lax.stop_gradient(h), jax.core.Tracer) for h in heavies):
            raise TypeError(
                "score_batch requires eager coordinates (jax.grad and "
                "jax.value_and_grad work eagerly without jax.jit)"
            )

        if not sum_terms:
            outs = []
            for b, h, s_i in zip(bounds, heavies, seeds, strict=True):
                if not dlpack_all_finite(h):
                    raise ValueError("Nonfinite coordinates in score_batch")
                e, _ = b._score_pose_unchecked(
                    h,
                    s_i,
                    needs_grad=False,
                    sum_terms=False,
                    apply_weights=apply_weights,
                )
                e_t = (
                    jnp.squeeze(e, axis=-1) if (e.ndim == 2 and e.shape[-1] == 1) else e
                )
                if not dlpack_all_finite(e_t.reshape(-1, 1)):
                    raise ValueError("Nonfinite energy in score_batch")
                outs.append(e_t)
            return jnp.stack(outs, axis=0)

        def _exec_batch(
            xs: tuple[jax.Array, ...], *, needs_grad: bool
        ) -> tuple[jax.Array, tuple[jax.Array, ...] | None]:
            for h in xs:
                if not dlpack_all_finite(h):
                    raise ValueError("Nonfinite coordinates in score_batch")
            comps = [
                b._leaf(h.astype(jnp.float32), _check_finite=False)
                for b, h in zip(bounds, xs, strict=True)
            ]
            _run_batch_opth_jax(
                [b._opth for b in bounds],
                comps,
                [b._h_copy for b in bounds],
                seeds,
                DEFAULT_ANNEAL_TRAJECTORIES,
            )
            energies: list[jax.Array] = []
            grads: list[jax.Array] = []
            for b, h, comp in zip(bounds, xs, comps, strict=True):
                dt = b._score_dtype
                live = comp.astype(dt)
                if (hc := b._leaf._heavy_copy) is not None:
                    live = copy_conformer_rows(
                        live[0], h.astype(dt), *hc[:3], n_rows=hc[3]
                    )[None, :, :]
                e_i, g_full = b.scorer.eval_eager(
                    live,
                    needs_grad=needs_grad,
                    sum_terms=True,
                    apply_weights=apply_weights,
                )
                e_s = (
                    jnp.squeeze(e_i, axis=0)
                    if (e_i.ndim > 0 and e_i.shape[0] == 1)
                    else e_i
                )
                if not dlpack_all_finite(e_s.reshape(-1, 1)):
                    raise ValueError("Nonfinite energy in score_batch")
                energies.append(e_s)
                if needs_grad:
                    assert g_full is not None
                    gh = dlpack_gather_rows(g_full[0], b.source_heavy_to_packed)
                    if not dlpack_all_finite(gh):
                        raise ValueError("Nonfinite gradient in score_batch")
                    grads.append(gh)
            return jnp.stack(energies, axis=0), (tuple(grads) if needs_grad else None)

        in_dtypes = tuple(h.dtype for h in heavies)

        @jax.custom_vjp
        def _eval_batch(xs: tuple[jax.Array, ...]) -> jax.Array:
            return _exec_batch(xs, needs_grad=False)[0]

        def _fwd_batch(xs: tuple[jax.Array, ...]):
            e_vec, grads = _exec_batch(xs, needs_grad=True)
            assert grads is not None
            return e_vec, grads

        def _bwd_batch(grads: tuple[jax.Array, ...], g_out: jax.Array):
            return (
                tuple(
                    (g * g_out[i].astype(g.dtype)).astype(dt)
                    for i, (g, dt) in enumerate(zip(grads, in_dtypes, strict=True))
                ),
            )

        _eval_batch.defvjp(_fwd_batch, _bwd_batch)
        return _eval_batch(heavies)

    __call__ = score_batch


_EnergyTensorStoreWriter._store_cls = EnergyTensorStore
