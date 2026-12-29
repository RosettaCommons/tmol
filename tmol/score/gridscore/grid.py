"""Construction and serialization of rigid-receptor energy grids."""

from __future__ import annotations

import math
import os
from dataclasses import KW_ONLY, dataclass, fields, replace
from functools import cache, partial
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from tmol.database import ParameterDatabase
from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType
from tmol.score._standard_terms import ElecEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm
from tmol.utility import resolve_device
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.elec import elec_global_columns, native_elec_global_parameters
from tmol_core.scoring.ljlk import (
    LJLK_GRID_TYPE_FIELDS,
    ljlk_global_columns,
    ljlk_type_columns,
)

from ._common import (
    _SharedReceptorTerms,
    _contiguous_on,
    _get_shared,
    _prepared_term,
    build_cell_list,
    cell_grid,
)
from .live_lk_ball import (
    _generate_reference_waters,
    _lk_ball_term,
    _rescale_reference_waters,
)
from .potentials.compiled import (
    bspline_prefilter_3d_inplace as _bspline_prefilter_3d_inplace,
    build_grid as _build_grid_op,
)

DEFAULT_VOXEL_SPACING = 0.25
DEFAULT_BBOX_PADDING = 4.0
_SERIALIZATION_VERSION = 3
OUT_OF_BOUNDS_PENALTY = 50.0
GRID_LK_BALL_WATER_DISTANCE = 2.65
GRID_LK_BALL_FADE = 1.0
_FP8_E4M3_MAX = 448.0
_FP16_MAX = 65504.0
_GPU_GEMM_MAX_AXIS = 192
LOW_PRECISION_GRID_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
SUPPORTED_GRID_DTYPES = (torch.float32, torch.float64, *LOW_PRECISION_GRID_DTYPES)
_BASE_GRID_NAMES = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
_LK_GRID_NAMES = ("lk_ball", "lk_ball_water", "lk_bridge")
_ALL_GRID_NAMES = _BASE_GRID_NAMES + _LK_GRID_NAMES
_SPLINE_PAIRS = tuple((f"{n}_coeffs", f"{n}_scales") for n in _ALL_GRID_NAMES)
_SPLINE_FIELDS = tuple(k for p in _SPLINE_PAIRS for k in p)
GRID_SCORE_TYPES = (
    ScoreType.fa_ljatr,
    ScoreType.fa_ljrep,
    ScoreType.fa_lk,
    ScoreType.fa_elec,
)
LK_BALL_SCORE_TYPES = (
    ScoreType.lk_ball_iso,
    ScoreType.lk_ball,
    ScoreType.lk_bridge,
    ScoreType.lk_bridge_uncpl,
)
LIVE_SCORE_TYPES = (ScoreType.hbond,) + LK_BALL_SCORE_TYPES


def _cast_grid(tensor, device, dtype):
    return tensor.to(device=device, dtype=dtype).contiguous()


_QUANT_MAX = {torch.float16: _FP16_MAX, torch.float8_e4m3fn: _FP8_E4M3_MAX}


def _quantize_grid_coefficients(
    coefficients: torch.Tensor | None,
    existing_scales: torch.Tensor | None,
    *,
    device: torch.device,
    target_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Convert spline coefficients to ``target_dtype`` with per-grid scales for FP8."""
    if coefficients is None:
        return None, None
    if coefficients.dtype == target_dtype and target_dtype in LOW_PRECISION_GRID_DTYPES:
        sc = (
            None
            if existing_scales is None
            else _cast_grid(existing_scales, device, torch.float32)
        )
        return coefficients.to(device=device).contiguous(), sc
    src = coefficients
    if existing_scales is not None:
        sh = (-1, 1, 1, 1) if src.dim() == 4 else (1, 1, 1)
        src = src.float() * existing_scales.to(
            device=src.device, dtype=torch.float32
        ).reshape(sh)
    if target_dtype in (torch.float32, torch.float64):
        return _cast_grid(src, device, target_dtype), None
    f32 = src.float()
    if target_dtype == torch.bfloat16 or (
        target_dtype == torch.float16
        and (not f32.numel() or float(f32.abs().max()) <= _FP16_MAX)
    ):
        return _cast_grid(f32, device, target_dtype), None
    if (max_v := _QUANT_MAX.get(target_dtype)) is None:
        raise ValueError(f"unsupported grid_dtype: {target_dtype}")
    if f32.dim() not in (3, 4):
        raise ValueError(f"expected 3D or 4D grid coefficients, got {f32.dim()}D")
    sh = (-1, 1, 1, 1) if f32.dim() == 4 else (1, 1, 1)
    ma = (
        f32.abs().amax(dim=(1, 2, 3)) if f32.dim() == 4 else f32.abs().amax().reshape(1)
    )
    sc = torch.where(ma > 0, ma / max_v, torch.ones_like(ma))
    q = (f32 / sc.reshape(sh)).clamp(-max_v, max_v)
    return _cast_grid(q, device, target_dtype), sc.to(device).contiguous()


def xform_rep(rep: torch.Tensor) -> torch.Tensor:
    """Map raw fa_rep from ``[0, inf)`` to Rosetta's bounded representation."""
    return torch.pow(rep + 1, -0.25)


def ixform_rep(transformed_rep: torch.Tensor) -> torch.Tensor:
    """Invert Rosetta's fa_rep grid transform."""
    return torch.pow(transformed_rep, -4) - 1


@cache
def _thomas_mirror_factors(
    n: int, device: torch.device
) -> tuple[torch.Tensor, tuple[float, ...], tuple[float, ...]]:
    cp, w, s = [0.0] * n, [0.0] * n, [0.0] * n
    s[0], cp[0] = 1.5, 0.5
    for k in range(1, n):
        lk = 2.0 if k == n - 1 else 1.0
        inv_d = 1.0 / (4.0 - lk * cp[k - 1])
        s[k], w[k], cp[k] = 6.0 * inv_d, lk * inv_d, 0.0 if k == n - 1 else inv_d
    return torch.tensor(s, dtype=torch.float64, device=device), tuple(w), tuple(cp)


@cache
def _mirror_spline_inverse_t(n: int, device: torch.device) -> torch.Tensor:
    inv = torch.eye(n, dtype=torch.float64, device="cpu")
    _solve_mirror_axis(inv, 0)
    return inv.T.contiguous().to(device)


@cache
def _has_triton_bspline() -> bool:
    try:
        import triton.language as tl
    except (ImportError, AttributeError):
        return False
    return all(hasattr(tl, name) for name in ("cast", "split", "join"))


def _can_use_native_bspline_prefilter(tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type in ("cpu", "cuda")
        and type(tensor) is torch.Tensor
        and not torch.compiler.is_compiling()
        and not torch._is_functional_tensor(tensor)
    )


def _solve_mirror_axis(coefficients, axis):
    n = coefficients.shape[axis]
    s, w, cp = _thomas_mirror_factors(n, coefficients.device)
    sh = [1] * coefficients.ndim
    sh[axis] = n
    coefficients.mul_(s.view(sh))
    sl = coefficients.unbind(axis)
    for k in range(1, n):
        sl[k].add_(sl[k - 1], alpha=-w[k])
    for k in range(n - 2, -1, -1):
        sl[k].add_(sl[k + 1], alpha=-cp[k])


def _solve_bspline_float64(coefficients: torch.Tensor) -> torch.Tensor:
    if coefficients.dtype != torch.float64:
        coefficients = coefficients.double()
    if 0 in coefficients.stride():
        coefficients = coefficients.contiguous()
    if coefficients.is_contiguous() and _can_use_native_bspline_prefilter(coefficients):
        sp = coefficients.shape[-3:]
        if coefficients.numel() and any(d > 1 for d in sp):
            _bspline_prefilter_3d_inplace(coefficients.view(-1, *sp))
        return coefficients
    gpu_gemm = coefficients.device.type != "cpu"
    for ax in range(coefficients.ndim - 3, coefficients.ndim):
        n = coefficients.shape[ax]
        if n <= 1:
            continue
        if gpu_gemm and n <= _GPU_GEMM_MAX_AXIS:
            inv_t = _mirror_spline_inverse_t(n, coefficients.device)
            coefficients = (coefficients.movedim(ax, -1) @ inv_t).movedim(-1, ax)
        else:
            _solve_mirror_axis(coefficients, ax)
    return coefficients


def _check_grid_shape(values: torch.Tensor) -> None:
    if values.ndim < 3:
        raise ValueError("grid values must have at least three dimensions")
    if any(s <= 0 for s in values.shape[-3:]):
        raise ValueError("spatial grid dimensions must be positive")


def compute_cubic_bspline_coefficients(values: torch.Tensor) -> torch.Tensor:
    """Compute separable cubic B-spline coefficients with mirror boundaries."""
    _check_grid_shape(values)
    det = values.detach()
    fmt = (
        torch.contiguous_format
        if _can_use_native_bspline_prefilter(det)
        else torch.preserve_format
    )
    c = det.to(dtype=torch.float64, copy=True, memory_format=fmt)
    return _solve_bspline_float64(c).to(values.dtype).contiguous()


@dataclass(frozen=True)
class GridGeometry:
    """Cubic grid geometry with zero-based tensor indices."""

    origin: torch.Tensor
    dims: tuple[int, int, int]
    voxel_spacing: float
    ligand_com: torch.Tensor
    max_radius: float

    def __post_init__(self):
        if len(self.dims) != 3 or any(d <= 0 for d in self.dims):
            raise ValueError("dims must contain three positive integers")
        if not math.isfinite(self.voxel_spacing) or self.voxel_spacing <= 0:
            raise ValueError("voxel_spacing must be finite and positive")

    def cartesian_from_zero_based_index(
        self, index: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Return the Cartesian position of a zero-based ``(x, y, z)`` node."""
        return self.origin + self.voxel_spacing * torch.as_tensor(
            index, dtype=self.origin.dtype, device=self.origin.device
        )

    def zero_based_index_from_cartesian(self, xyz: torch.Tensor) -> torch.Tensor:
        """Return the continuous zero-based grid index of a Cartesian point."""
        return (xyz - self.origin) / self.voxel_spacing

    def _map_tensors(self, move):
        return replace(self, origin=move(self.origin), ligand_com=move(self.ligand_com))

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(GridGeometry)}

    @classmethod
    def from_dict(cls, state: dict) -> "GridGeometry":
        return cls(
            origin=state["origin"],
            dims=tuple(state["dims"]),
            voxel_spacing=float(state["voxel_spacing"]),
            ligand_com=state["ligand_com"],
            max_radius=float(state["max_radius"]),
        )


@dataclass(frozen=True)
class GridSet:
    """All grids and metadata needed by later rigid-receptor scoring stages."""

    geometry: GridGeometry
    atom_type_names: tuple[str, ...]
    atom_type_indices: torch.Tensor
    fa_atr: torch.Tensor
    fa_rep: torch.Tensor
    fa_sol: torch.Tensor
    fa_elec: torch.Tensor
    _: KW_ONLY
    lk_ball: torch.Tensor | None = None
    lk_ball_water: torch.Tensor | None = None
    lk_bridge: torch.Tensor | None = None
    lk_ball_enabled: bool = False
    lk_bridge_enabled: bool = False
    lk_ball_weights: torch.Tensor | None = None
    fa_atr_coeffs: torch.Tensor | None = None
    fa_rep_coeffs: torch.Tensor | None = None
    fa_sol_coeffs: torch.Tensor | None = None
    fa_elec_coeffs: torch.Tensor | None = None
    lk_ball_coeffs: torch.Tensor | None = None
    lk_ball_water_coeffs: torch.Tensor | None = None
    lk_bridge_coeffs: torch.Tensor | None = None
    fa_atr_scales: torch.Tensor | None = None
    fa_rep_scales: torch.Tensor | None = None
    fa_sol_scales: torch.Tensor | None = None
    fa_elec_scales: torch.Tensor | None = None
    lk_ball_scales: torch.Tensor | None = None
    lk_ball_water_scales: torch.Tensor | None = None
    lk_bridge_scales: torch.Tensor | None = None

    def __post_init__(self):
        if self.atom_type_indices.shape != (len(self.atom_type_names),):
            raise ValueError("atom_type_indices must have one entry per grid type")
        lk = [getattr(self, n) is not None for n in _LK_GRID_NAMES]
        if any(lk) and not all(lk):
            raise ValueError("all three LK-ball grid families must be present together")
        pending = {}
        for name in _ALL_GRID_NAMES:
            g, cn = getattr(self, name), f"{name}_coeffs"
            c = getattr(self, cn)
            if g is None:
                if name in _BASE_GRID_NAMES:
                    raise ValueError(f"{name} must not be None")
                if c is not None:
                    raise ValueError(f"{cn} requires {name}")
            elif c is None:
                _check_grid_shape(g)
                pending[cn] = g
            elif c.shape != g.shape:
                raise ValueError(f"{cn} must match {name} shape")
        for cn, g in pending.items():
            object.__setattr__(self, cn, compute_cubic_bspline_coefficients(g))

    @property
    def atom_type_to_grid(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.atom_type_names)}

    @property
    def fa_lk(self) -> torch.Tensor:
        return self.fa_sol

    def save(self, path: str | os.PathLike) -> None:
        """Serialize grids and geometry as a versioned ``torch.save`` dictionary."""
        state = {f.name: getattr(self, f.name) for f in fields(GridSet)}
        state.update(
            version=_SERIALIZATION_VERSION,
            geometry=self.geometry.as_dict(),
            atom_type_to_grid=self.atom_type_to_grid,
        )
        torch.save(state, Path(path))

    @classmethod
    def load(
        cls, path: str | os.PathLike, *, device: str | torch.device | None = None
    ) -> "GridSet":
        """Load a grid file produced by :meth:`save`."""
        st = torch.load(
            Path(path), map_location=resolve_device(device), weights_only=True
        )
        if st.get("version") != _SERIALIZATION_VERSION:
            raise ValueError(
                f"unsupported grid serialization version: {st.get('version')}"
            )
        names = tuple(st["atom_type_names"])
        if st["atom_type_to_grid"] != {n: i for i, n in enumerate(names)}:
            raise ValueError("serialized atom_type_to_grid is inconsistent")
        return cls(
            geometry=GridGeometry.from_dict(st["geometry"]),
            atom_type_names=names,
            atom_type_indices=st["atom_type_indices"],
            lk_ball_enabled=bool(st.get("lk_ball_enabled", False)),
            lk_bridge_enabled=bool(st.get("lk_bridge_enabled", False)),
            lk_ball_weights=st.get("lk_ball_weights"),
            **{n: st[n] for n in _ALL_GRID_NAMES},
            **{n: st.get(n) for n in _SPLINE_FIELDS},
        )

    @property
    def has_coeff_scales(self) -> bool:
        return any(getattr(self, sc) is not None for _, sc in _SPLINE_PAIRS)

    @property
    def coeff_nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for n in _SPLINE_FIELDS
            if (t := getattr(self, n)) is not None
        )

    def on(
        self,
        *,
        grid_dtype: torch.dtype | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> "GridSet":
        """Cache ``to(device, dtype, grid_dtype=...)`` per target."""
        cache = self.__dict__.setdefault("_device_copies", {})
        dev = resolve_device(device)
        dt = torch.get_default_dtype() if dtype is None else dtype
        key = (dev, dt, grid_dtype)
        if key not in cache:
            cache[key] = self.to(dev, dt, grid_dtype=grid_dtype)
        return cache[key]

    def to(
        self,
        device: str | torch.device,
        dtype: torch.dtype | None = None,
        *,
        grid_dtype: torch.dtype | None = None,
    ) -> "GridSet":
        """Return a copy of this grid set on ``device`` for interpolation."""
        dev = torch.device(device)
        if grid_dtype is not None and grid_dtype not in SUPPORTED_GRID_DTYPES:
            raise ValueError(
                f"grid_dtype must be one of {SUPPORTED_GRID_DTYPES}, got {grid_dtype}"
            )
        comp = self.geometry.origin.dtype if dtype is None else dtype
        if grid_dtype in LOW_PRECISION_GRID_DTYPES and comp != torch.float32:
            raise ValueError(
                f"low-precision grid_dtype={grid_dtype} requires float32 compute dtype, got {comp}"
            )
        if grid_dtype is None:
            grid_dtype = (
                self.fa_atr_coeffs.dtype
                if comp == torch.float32
                and self.fa_atr_coeffs is not None
                and self.fa_atr_coeffs.dtype in LOW_PRECISION_GRID_DTYPES
                else comp
            )

        def move(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return value.to(
                device=dev,
                dtype=dtype if value.dtype.is_floating_point else value.dtype,
            )

        moved = {}
        for cn, sn in _SPLINE_PAIRS:
            moved[cn], moved[sn] = _quantize_grid_coefficients(
                getattr(self, cn),
                getattr(self, sn),
                device=dev,
                target_dtype=grid_dtype,
            )
        return replace(
            self,
            geometry=self.geometry._map_tensors(move),
            atom_type_indices=move(self.atom_type_indices),
            lk_ball_weights=move(self.lk_ball_weights),
            **moved,
        )


def _score_weights(sfxn, score_types, device, dtype):
    return torch.stack([sfxn.get_weight(t) for t in score_types]).to(
        device=device, dtype=dtype
    )


def compute_grid_geometry(
    ligand_coords: torch.Tensor,
    voxel_spacing: float = DEFAULT_VOXEL_SPACING,
    bbox_padding: float = DEFAULT_BBOX_PADDING,
) -> GridGeometry:
    """Compute the exact M2 ligand-centered cubic grid geometry."""
    if not ligand_coords.shape[0]:
        raise ValueError("at least one ligand atom is required")
    if not ligand_coords.dtype.is_floating_point:
        raise TypeError("ligand_coords must have a floating-point dtype")
    c = ligand_coords.detach().to(device="cpu", dtype=torch.float64)
    com = torch.mean(c, dim=0)
    rad = max(float(torch.linalg.vector_norm(c - com, dim=1).max()), 1.5 * bbox_padding)
    half = rad + bbox_padding
    dim = math.ceil(2 * half / voxel_spacing)
    return GridGeometry(com - half, (dim, dim, dim), float(voxel_spacing), com, rad)


def probe_atom_types_from_name3(
    pose_stack: PoseStack, ligand_name3: str = "LG1"
) -> tuple[str, ...]:
    """Return the sorted unique chemical atom types in matching ligand blocks."""
    pbt = pose_stack.packed_block_types
    names = {
        a.atom_type
        for i in pose_stack.block_type_ind.reshape(-1).tolist()
        if i >= 0 and pbt.active_block_types[i].name3 == ligand_name3
        for a in pbt.active_block_types[i].atoms
    }
    if not names:
        raise ValueError(f"no ligand block type with name3={ligand_name3!r}")
    return tuple(sorted(names))


def _setup_scoring_parameters(
    pose_stack: PoseStack, param_db: ParameterDatabase
) -> tuple[LJLKEnergyTerm, ElecEnergyTerm]:
    return (
        _prepared_term(LJLKEnergyTerm, pose_stack, param_db),
        _prepared_term(ElecEnergyTerm, pose_stack, param_db),
    )


def _pack_parameter_tensors(
    ljlk_term: LJLKEnergyTerm, elec_term: ElecEnergyTerm
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.stack(
            [getattr(ljlk_term.type_params, k) for k in LJLK_GRID_TYPE_FIELDS], dim=1
        ).double(),
        torch.stack(ljlk_global_columns(ljlk_term.global_params), dim=1).double(),
        torch.stack(elec_global_columns(elec_term.global_params)).double(),
    )


def _extract_ligand_and_receptor_atoms(
    pose_stack: PoseStack,
    ligand_name3: str,
    reference_waters: torch.Tensor | None = None,
    excluded_receptor_blocks=(),
):
    pbt, dev = pose_stack.packed_block_types, pose_stack.device
    bts = pose_stack.block_type_ind64[0]
    real, safe = bts >= 0, bts.clamp(min=0)
    atom_real = pbt.atom_is_real[safe]
    is_lig_bt = torch.tensor(
        [bt.name3 == ligand_name3 for bt in pbt.active_block_types],
        dtype=torch.bool,
        device=dev,
    )
    is_lig = real & is_lig_bt[safe]
    is_rec = real & ~is_lig
    if excluded_receptor_blocks:
        is_rec[list(excluded_receptor_blocks)] = False
    offs, c = pose_stack.block_coord_offset64[0], pose_stack.coords[0]
    lb, la = (atom_real & is_lig[:, None]).nonzero(as_tuple=True)
    if not lb.numel():
        raise ValueError(f"no ligand block with name3={ligand_name3!r} in pose")
    rb, ra = (atom_real & is_rec[:, None]).nonzero(as_tuple=True)
    if not rb.numel():
        raise ValueError("pose contains no receptor atoms")
    rt, rslots = safe[rb], offs[rb] + ra

    def f64(t):
        return t.detach().to(dtype=torch.float64).contiguous()

    return (
        f64(c[offs[lb] + la]),
        f64(c[rslots]),
        pbt.atom_types[rt, ra].to(torch.int64).contiguous(),
        f64(pbt.elec_partial_charge[rt, ra]),
        None if reference_waters is None else f64(reference_waters[rslots]),
    )


def _cull_receptor(rc, rt, rq, rw, origin, dims, sp, max_dis, build_lk):
    n = rc.shape[0] if rc.ndim == 2 else -1
    ok = (
        rc.shape == (n, 3)
        and rt.shape == rq.shape == (n,)
        and origin.shape == (3,)
        and (not build_lk or (rw.ndim == 3 and rw.shape[0] in (0, n)))
    )
    if not (ok and math.isfinite(max_dis) and max_dis > 0 and n > 1):
        return None
    dt, dev = rc.dtype, rc.device
    o_ref, sp_ref = origin.to(dtype=dt), torch.tensor(sp, dtype=dt, device=dev)
    d64 = torch.tensor([d - 1 for d in dims], dtype=torch.float64, device=dev)
    o64, sp64 = o_ref.double(), sp_ref.double()
    hi_ex, hi_nf = o64 + d64 * sp64, (o_ref + d64.to(dt) * sp_ref).to(torch.float64)
    lo = torch.minimum(o64, torch.minimum(hi_ex, hi_nf))
    hi = torch.maximum(o64, torch.maximum(hi_ex, hi_nf))
    ulp = (torch.maximum(lo.abs(), hi.abs()) + d64 * sp64.abs()) * (
        4.0 * torch.finfo(dt).eps
    )
    margin = max_dis + 1e-3 + ulp
    valid = torch.isfinite(lo) & torch.isfinite(hi) & torch.isfinite(margin)
    c64 = rc.to(torch.float64)
    keep_i = (
        ((~valid) | ((c64 >= lo - margin) & (c64 <= hi + margin)))
        .all(dim=1)
        .nonzero(as_tuple=True)[0]
    )
    return (keep_i if keep_i.numel() else slice(1)) if keep_i.numel() < n else None


def compute_receptor_grids(
    receptor_coords: torch.Tensor,
    receptor_types: torch.Tensor,
    receptor_charges: torch.Tensor,
    probe_types: torch.Tensor,
    origin: torch.Tensor,
    dims: tuple[int, int, int],
    voxel_spacing: float,
    ljlk_type_params: torch.Tensor,
    ljlk_global_params: torch.Tensor,
    elec_global_params: torch.Tensor,
    *,
    receptor_waters: torch.Tensor | None = None,
    lk_ball_weights: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
) -> list[torch.Tensor]:
    """Receptor-vs-probe grids on ``device``: ``[fa_atr, fa_rep, fa_sol, fa_elec]`` (+ LK-ball)."""
    dev = torch.device(device)
    fmap = dict(zip(LJLK_GRID_TYPE_FIELDS, ljlk_type_params.unbind(1), strict=True))
    fmap["is_hydrogen"] = torch.zeros_like(fmap["lj_radius"])
    ljlk_type_params = torch.stack(ljlk_type_columns(fmap, torch.sqrt), dim=1)
    elec_global_params = torch.from_numpy(
        native_elec_global_parameters(
            elec_global_params.cpu(),
            dtype=np.float32 if receptor_coords.dtype == torch.float32 else np.float64,
        )
    )
    ljlk_global_params = ljlk_global_params.cpu().contiguous()
    max_dis = max(float(ljlk_global_params[0, 0]), float(elec_global_params[0, 4]))
    build_lk = lk_ball_weights is not None
    on = partial(_contiguous_on, dev)
    receptor_coords = on(receptor_coords)
    receptor_types = on(receptor_types)
    receptor_charges = on(receptor_charges)
    origin = on(origin)
    receptor_waters = (
        on(receptor_waters)
        if build_lk and receptor_waters is not None
        else receptor_coords.new_empty((0, 4, 3), device=dev)
    )
    keep = _cull_receptor(
        receptor_coords,
        receptor_types,
        receptor_charges,
        receptor_waters,
        origin,
        dims,
        voxel_spacing,
        max_dis,
        build_lk,
    )
    if keep is not None:
        receptor_coords = receptor_coords[keep].contiguous()
        receptor_types = receptor_types[keep].contiguous()
        receptor_charges = receptor_charges[keep].contiguous()
        if build_lk and receptor_waters.shape[0] > 0:
            receptor_waters = receptor_waters[keep].contiguous()
    co, cd = cell_grid(receptor_coords, max_dis)
    cl_off, cl_idx = build_cell_list(receptor_coords, co, cd, max_dis)
    lk_ball_weights = (
        torch.zeros(4, dtype=torch.float64, device="cpu")
        if lk_ball_weights is None
        else lk_ball_weights.cpu().contiguous()
    )
    grids = _build_grid_op(
        receptor_coords,
        receptor_types,
        receptor_charges,
        receptor_waters,
        on(probe_types),
        on(ljlk_type_params),
        ljlk_global_params,
        elec_global_params,
        lk_ball_weights,
        *map(on, (cl_off, cl_idx, co, cd)),
        origin,
        torch.tensor(dims, dtype=torch.int64, device="cpu"),
        float(voxel_spacing),
        build_lk,
    )
    typed = (probe_types.shape[0], *dims)
    return [
        g.view(s)
        for g, s in zip(grids, (typed, typed, typed, tuple(dims), typed, typed, typed))
    ]


def build_grid(
    pose_stack: PoseStack,
    probe_atom_types: Sequence[str],
    param_db: ParameterDatabase,
    *,
    score_function: ScoreFunction | None = None,
    ligand_name3: str = "LG1",
    voxel_spacing: float = DEFAULT_VOXEL_SPACING,
    bbox_padding: float = DEFAULT_BBOX_PADDING,
    excluded_receptor_blocks: tuple[int, ...] = (),
    build_lk_ball: bool = False,
    device: str | torch.device | None = None,
    _shared: _SharedReceptorTerms | None = None,
) -> GridSet:
    """Build beta16 all-atom grids and optional Rosetta-style LK-ball grids."""
    if pose_stack.n_poses != 1:
        raise ValueError("M2b grid construction supports exactly one pose")
    if len(set(excluded_receptor_blocks)) != len(excluded_receptor_blocks):
        raise ValueError("excluded_receptor_blocks must not contain duplicates")
    if any(b < 0 or b >= pose_stack.max_n_blocks for b in excluded_receptor_blocks):
        raise ValueError("excluded receptor block is out of range")
    names = tuple(sorted(set(probe_atom_types)))
    if not names:
        raise ValueError("at least one probe atom type is required")

    terms = None if _shared is None else (_shared.ljlk_term, _shared.elec_term)
    if terms is None or any(t is None for t in terms):
        terms = _setup_scoring_parameters(pose_stack, param_db)
        if _shared is not None:
            _shared.ljlk_term, _shared.elec_term = terms
    rows = {a.name: i for i, a in enumerate(param_db.chemical.atom_types)}
    if unk := [n for n in names if n not in rows]:
        raise ValueError(f"unknown probe atom types: {unk}")
    pidx = torch.tensor([rows[n] for n in names], dtype=torch.int64, device="cpu")

    ref_w = lkw = None
    if build_lk_ball:
        lkt: LKBallEnergyTerm = _lk_ball_term(_shared, pose_stack, param_db)
        if _shared is not None:
            bw = _get_shared(
                _shared, "reference_waters", _generate_reference_waters, pose_stack, lkt
            )
            ref_w = _rescale_reference_waters(
                pose_stack, bw, lkt, GRID_LK_BALL_WATER_DISTANCE
            )
        else:
            ref_w = _generate_reference_waters(
                pose_stack, lkt, water_distance=GRID_LK_BALL_WATER_DISTANCE
            )
        sfxn = score_function or beta2016_score_function(device=torch.device("cpu"))
        lkw = _score_weights(sfxn, LK_BALL_SCORE_TYPES, "cpu", torch.float64)

    lc, rc, rt, rq, rw = _extract_ligand_and_receptor_atoms(
        pose_stack, ligand_name3, ref_w, tuple(excluded_receptor_blocks)
    )
    geom = compute_grid_geometry(lc, voxel_spacing, bbox_padding)
    params = _pack_parameter_tensors(*terms)
    dev = resolve_device(device)
    grids = compute_receptor_grids(
        rc,
        rt,
        rq,
        pidx,
        geom.origin,
        geom.dims,
        geom.voxel_spacing,
        *params,
        receptor_waters=rw,
        lk_ball_weights=lkw,
        device=dev,
    )
    gnames = _ALL_GRID_NAMES if build_lk_ball else _BASE_GRID_NAMES
    on = partial(_contiguous_on, dev)
    return GridSet(
        geometry=geom._map_tensors(on),
        atom_type_names=names,
        atom_type_indices=on(pidx),
        **dict(zip(gnames, grids[: len(gnames)], strict=True)),
        lk_ball_enabled=build_lk_ball and bool(torch.any(lkw != 0)),
        lk_bridge_enabled=build_lk_ball and bool(torch.any(lkw[2:] != 0)),
        lk_ball_weights=on(lkw) if build_lk_ball else None,
    )
