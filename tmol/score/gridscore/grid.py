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
from .potentials import compiled as _ops

DEFAULT_VOXEL_SPACING, DEFAULT_BBOX_PADDING = 0.25, 4.0
_SERIALIZATION_VERSION, OUT_OF_BOUNDS_PENALTY = 3, 50.0
GRID_LK_BALL_WATER_DISTANCE, GRID_LK_BALL_FADE = 2.65, 1.0
_FP8_E4M3_MAX, _FP16_MAX, _GPU_GEMM_MAX_AXIS = 448.0, 65504.0, 192
LOW_PRECISION_GRID_DTYPES = (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
SUPPORTED_GRID_DTYPES = (torch.float32, torch.float64, *LOW_PRECISION_GRID_DTYPES)
_BASE_GRID_NAMES = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
_LK_GRID_NAMES = ("lk_ball", "lk_ball_water", "lk_bridge")
_META_FIELDS = ("atom_type_indices", "lk_ball_weights")
_ALL_GRID_NAMES = _BASE_GRID_NAMES + _LK_GRID_NAMES
_SPLINE_PAIRS = tuple((f"{n}_coeffs", f"{n}_scales") for n in _ALL_GRID_NAMES)
_SPLINE_FIELDS = tuple(k for p in _SPLINE_PAIRS for k in p)
_ST = ScoreType
GRID_SCORE_TYPES = (_ST.fa_ljatr, _ST.fa_ljrep, _ST.fa_lk, _ST.fa_elec)
LK_BALL_SCORE_TYPES = (_ST.lk_ball_iso, _ST.lk_ball, _ST.lk_bridge, _ST.lk_bridge_uncpl)
LIVE_SCORE_TYPES = (_ST.hbond, *LK_BALL_SCORE_TYPES)
_QUANT_MAX = {torch.float16: _FP16_MAX, torch.float8_e4m3fn: _FP8_E4M3_MAX}


def _quantize_grid_coefficients(coefficients, existing_scales, *, device, target_dtype):
    """Convert spline coefficients to ``target_dtype`` with per-grid scales for FP8."""
    if (c := coefficients) is None:
        return None, None

    def cast(t, dt=target_dtype):
        return t.to(device=device, dtype=dt).contiguous()

    es = existing_scales
    if c.dtype == target_dtype and target_dtype in LOW_PRECISION_GRID_DTYPES:
        return cast(c), None if es is None else cast(es, torch.float32)
    sh = (-1, 1, 1, 1) if c.dim() == 4 else (1, 1, 1)
    if es is not None:
        c = c.float() * es.to(c.device, torch.float32).reshape(sh)
    if target_dtype in (torch.float32, torch.float64):
        return cast(c), None
    c = c.float()
    fp16_ok = target_dtype == torch.float16 and (
        not c.numel() or float(c.abs().max()) <= _FP16_MAX
    )
    if target_dtype == torch.bfloat16 or fp16_ok:
        return cast(c), None
    if (max_v := _QUANT_MAX.get(target_dtype)) is None:
        raise ValueError(f"unsupported grid_dtype: {target_dtype}")
    if c.dim() not in (3, 4):
        raise ValueError(f"expected 3D or 4D grid coefficients, got {c.dim()}D")
    ma = c.abs().amax(dim=(1, 2, 3)) if c.dim() == 4 else c.abs().amax().reshape(1)
    sc = torch.where(ma > 0, ma / max_v, torch.ones_like(ma))
    return cast((c / sc.reshape(sh)).clamp(-max_v, max_v)), cast(sc, sc.dtype)


def xform_rep(rep: torch.Tensor) -> torch.Tensor:
    """Map raw fa_rep from ``[0, inf)`` to Rosetta's bounded representation."""
    return torch.pow(rep + 1, -0.25)


def ixform_rep(transformed_rep: torch.Tensor) -> torch.Tensor:
    """Invert Rosetta's fa_rep grid transform."""
    return torch.pow(transformed_rep, -4) - 1


@cache
def _thomas_mirror_factors(n, device):
    cp, w, s = [0.0] * n, [0.0] * n, [0.0] * n
    s[0], cp[0] = 1.5, 0.5
    for k in range(1, n):
        lk = 2.0 if k == n - 1 else 1.0
        inv_d = 1.0 / (4.0 - lk * cp[k - 1])
        s[k], w[k], cp[k] = 6.0 * inv_d, lk * inv_d, 0.0 if k == n - 1 else inv_d
    return torch.tensor(s, dtype=torch.float64, device=device), tuple(w), tuple(cp)


@cache
def _mirror_spline_inverse_t(n, device):
    inv = torch.eye(n, dtype=torch.float64, device="cpu")
    _solve_mirror_axis(inv, 0)
    return inv.T.contiguous().to(device)


@cache
def _has_triton_bspline():
    try:
        import triton.language as tl
    except (ImportError, AttributeError):
        return False
    return all(hasattr(tl, name) for name in ("cast", "split", "join"))


def _can_use_native_bspline_prefilter(tensor):
    return (
        tensor.device.type in ("cpu", "cuda")
        and type(tensor) is torch.Tensor
        and not (torch.compiler.is_compiling() or torch._is_functional_tensor(tensor))
    )


def _solve_mirror_axis(coefficients, axis):
    n = coefficients.shape[axis]
    s, w, cp = _thomas_mirror_factors(n, coefficients.device)
    shape = [1] * coefficients.ndim
    shape[axis] = n
    coefficients.mul_(s.view(shape))
    sl = coefficients.unbind(axis)
    for k in range(1, n):
        sl[k].add_(sl[k - 1], alpha=-w[k])
    for k in range(n - 2, -1, -1):
        sl[k].add_(sl[k + 1], alpha=-cp[k])


def _solve_bspline_float64(coefficients):
    c = coefficients.double()
    c = c.contiguous() if 0 in c.stride() else c
    if c.is_contiguous() and _can_use_native_bspline_prefilter(c):
        sp = c.shape[-3:]
        if c.numel() and any(d > 1 for d in sp):
            _ops.bspline_prefilter_3d_inplace(c.view(-1, *sp))
        return c
    use_gemm = c.device.type != "cpu"
    for ax in range(c.ndim - 3, c.ndim):
        if (n := c.shape[ax]) <= 1:
            continue
        if use_gemm and n <= _GPU_GEMM_MAX_AXIS:
            inv = _mirror_spline_inverse_t(n, c.device)
            c = (c.movedim(ax, -1) @ inv).movedim(-1, ax)
        else:
            _solve_mirror_axis(c, ax)
    return c


def _check_grid_shape(values):
    if values.ndim < 3:
        raise ValueError("grid values must have at least three dimensions")
    if any(s <= 0 for s in values.shape[-3:]):
        raise ValueError("spatial grid dimensions must be positive")


def compute_cubic_bspline_coefficients(values: torch.Tensor) -> torch.Tensor:
    """Compute separable cubic B-spline coefficients with mirror boundaries."""
    _check_grid_shape(values)
    det = values.detach()
    native = _can_use_native_bspline_prefilter(det)
    fmt = torch.contiguous_format if native else torch.preserve_format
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
        idx = torch.as_tensor(index, dtype=self.origin.dtype, device=self.origin.device)
        return self.origin + self.voxel_spacing * idx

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
        if len({getattr(self, n) is None for n in _LK_GRID_NAMES}) > 1:
            raise ValueError("all three LK-ball grid families must be present together")
        pending = {}
        for name in _ALL_GRID_NAMES:
            g, c = getattr(self, name), getattr(self, cn := f"{name}_coeffs")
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
        state["version"] = _SERIALIZATION_VERSION
        state["geometry"] = self.geometry.as_dict()
        state["atom_type_to_grid"] = self.atom_type_to_grid
        torch.save(state, Path(path))

    @classmethod
    def load(
        cls, path: str | os.PathLike, *, device: str | torch.device | None = None
    ) -> "GridSet":
        """Load a grid file produced by :meth:`save`."""
        dev = resolve_device(device)
        st = torch.load(Path(path), map_location=dev, weights_only=True)
        if (ver := st.get("version")) != _SERIALIZATION_VERSION:
            raise ValueError(f"unsupported grid serialization version: {ver}")
        names = tuple(st["atom_type_names"])
        if st["atom_type_to_grid"] != {n: i for i, n in enumerate(names)}:
            raise ValueError("serialized atom_type_to_grid is inconsistent")
        loaded = {k: st.get(k) for k in ("lk_ball_weights", *_SPLINE_FIELDS)}
        loaded |= {n: st[n] for n in _ALL_GRID_NAMES}
        return cls(
            geometry=GridGeometry.from_dict(st["geometry"]),
            atom_type_names=names,
            atom_type_indices=st["atom_type_indices"],
            lk_ball_enabled=bool(st.get("lk_ball_enabled", False)),
            lk_bridge_enabled=bool(st.get("lk_bridge_enabled", False)),
            **loaded,
        )

    @property
    def has_coeff_scales(self) -> bool:
        return any(getattr(self, sc) is not None for _, sc in _SPLINE_PAIRS)

    @property
    def coeff_nbytes(self) -> int:
        vals = (getattr(self, n) for n in _SPLINE_FIELDS)
        return sum(t.numel() * t.element_size() for t in vals if t is not None)

    def on(
        self,
        *,
        grid_dtype: torch.dtype | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> "GridSet":
        """Cache ``to(device, dtype, grid_dtype=...)`` per target."""
        cache_ = self.__dict__.setdefault("_device_copies", {})
        dev = resolve_device(device)
        dt = torch.get_default_dtype() if dtype is None else dtype
        if (key := (dev, dt, grid_dtype)) not in cache_:
            cache_[key] = self.to(dev, dt, grid_dtype=grid_dtype)
        return cache_[key]

    def to(
        self,
        device: str | torch.device,
        dtype: torch.dtype | None = None,
        *,
        grid_dtype: torch.dtype | None = None,
    ) -> "GridSet":
        """Return a copy of this grid set on ``device`` for interpolation."""
        dev, gd = torch.device(device), grid_dtype
        if gd is not None and gd not in SUPPORTED_GRID_DTYPES:
            msg = f"grid_dtype must be one of {SUPPORTED_GRID_DTYPES}, got {gd}"
            raise ValueError(msg)
        comp = self.geometry.origin.dtype if dtype is None else dtype
        if gd in LOW_PRECISION_GRID_DTYPES and comp != torch.float32:
            msg = f"low-precision grid_dtype={gd} requires float32 compute dtype, got {comp}"
            raise ValueError(msg)
        if gd is None:
            ac = self.fa_atr_coeffs
            low = ac is not None and ac.dtype in LOW_PRECISION_GRID_DTYPES
            gd = ac.dtype if comp == torch.float32 and low else comp

        def move(v):
            if v is None:
                return None
            return v.to(dev, dtype if v.is_floating_point() else None)

        q = partial(_quantize_grid_coefficients, device=dev, target_dtype=gd)
        moved = {k: move(getattr(self, k)) for k in _META_FIELDS}
        for cn, sn in _SPLINE_PAIRS:
            moved[cn], moved[sn] = q(getattr(self, cn), getattr(self, sn))
        return replace(self, geometry=self.geometry._map_tensors(move), **moved)


def _score_weights(sfxn, score_types, device, dtype):
    return torch.stack([sfxn.get_weight(t) for t in score_types]).to(device, dtype)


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
    bts = pose_stack.packed_block_types.active_block_types
    names = {
        a.atom_type
        for i in pose_stack.block_type_ind.reshape(-1).tolist()
        if i >= 0 and bts[i].name3 == ligand_name3
        for a in bts[i].atoms
    }
    if not names:
        raise ValueError(f"no ligand block type with name3={ligand_name3!r}")
    return tuple(sorted(names))


def _setup_scoring_parameters(pose_stack, param_db):
    return tuple(
        _prepared_term(c, pose_stack, param_db)
        for c in (LJLKEnergyTerm, ElecEnergyTerm)
    )


def _pack_parameter_tensors(ljlk_term, elec_term):
    tp = [getattr(ljlk_term.type_params, k) for k in LJLK_GRID_TYPE_FIELDS]
    return (
        torch.stack(tp, dim=1).double(),
        torch.stack(ljlk_global_columns(ljlk_term.global_params), dim=1).double(),
        torch.stack(elec_global_columns(elec_term.global_params)).double(),
    )


def _extract_ligand_and_receptor_atoms(
    pose_stack, ligand_name3, reference_waters=None, excluded_receptor_blocks=()
):
    pbt, dev = pose_stack.packed_block_types, pose_stack.device
    bts = pose_stack.block_type_ind64[0]
    real, safe = bts >= 0, bts.clamp(min=0)
    lig_bt = [bt.name3 == ligand_name3 for bt in pbt.active_block_types]
    is_lig = real & torch.tensor(lig_bt, dtype=torch.bool, device=dev)[safe]
    is_rec = real & ~is_lig
    if excluded_receptor_blocks:
        is_rec[list(excluded_receptor_blocks)] = False
    offs, coords = pose_stack.block_coord_offset64[0], pose_stack.coords[0]
    areal = pbt.atom_is_real[safe]
    lb, la = (areal & is_lig[:, None]).nonzero(as_tuple=True)
    if not lb.numel():
        raise ValueError(f"no ligand block with name3={ligand_name3!r} in pose")
    rb, ra = (areal & is_rec[:, None]).nonzero(as_tuple=True)
    if not rb.numel():
        raise ValueError("pose contains no receptor atoms")
    rt, rslots = safe[rb], offs[rb] + ra

    def f64(t):
        return t.detach().double().contiguous()

    return (
        f64(coords[offs[lb] + la]),
        f64(coords[rslots]),
        pbt.atom_types[rt, ra].to(torch.int64).contiguous(),
        f64(pbt.elec_partial_charge[rt, ra]),
        None if reference_waters is None else f64(reference_waters[rslots]),
    )


def _cull_receptor(rc, rt, rq, rw, origin, dims, sp, max_dis, build_lk):
    n = rc.shape[0] if rc.ndim == 2 else -1
    ok = rc.shape == (n, 3) and rt.shape == rq.shape == (n,) and origin.shape == (3,)
    ok = ok and (not build_lk or (rw.ndim == 3 and rw.shape[0] in (0, n)))
    if not (ok and math.isfinite(max_dis) and max_dis > 0 and n > 1):
        return None
    dt, dev = rc.dtype, rc.device
    o_ref, sp_ref = origin.to(dtype=dt), torch.tensor(sp, dtype=dt, device=dev)
    d64 = torch.tensor([d - 1 for d in dims], dtype=torch.float64, device=dev)
    o64, sp64 = o_ref.double(), sp_ref.double()
    hi_ex, hi_nf = o64 + d64 * sp64, (o_ref + d64.to(dt) * sp_ref).double()
    lo = torch.minimum(o64, torch.minimum(hi_ex, hi_nf))
    hi = torch.maximum(o64, torch.maximum(hi_ex, hi_nf))
    span = torch.maximum(lo.abs(), hi.abs()) + d64 * sp64.abs()
    margin = max_dis + 1e-3 + span * (4.0 * torch.finfo(dt).eps)
    valid = torch.isfinite(lo) & torch.isfinite(hi) & torch.isfinite(margin)
    c64 = rc.double()
    in_box = (~valid) | ((c64 >= lo - margin) & (c64 <= hi + margin))
    keep_i = in_box.all(dim=1).nonzero(as_tuple=True)[0]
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
    on = partial(_contiguous_on, torch.device(device))
    fmap = dict(zip(LJLK_GRID_TYPE_FIELDS, ljlk_type_params.unbind(1), strict=True))
    fmap["is_hydrogen"] = torch.zeros_like(fmap["lj_radius"])
    lj_t = torch.stack(ljlk_type_columns(fmap, torch.sqrt), dim=1)
    edt = np.float32 if receptor_coords.dtype == torch.float32 else np.float64
    el_raw = native_elec_global_parameters(elec_global_params.cpu(), dtype=edt)
    el_g, lj_g = torch.from_numpy(el_raw), ljlk_global_params.cpu().contiguous()
    max_dis = max(float(lj_g[0, 0]), float(el_g[0, 4]))
    build_lk = lk_ball_weights is not None
    rec = [on(t) for t in (receptor_coords, receptor_types, receptor_charges)]
    orig, has_rw = on(origin), build_lk and receptor_waters is not None
    rw = on(receptor_waters) if has_rw else rec[0].new_empty((0, 4, 3))
    keep = _cull_receptor(*rec, rw, orig, dims, voxel_spacing, max_dis, build_lk)
    if keep is not None:
        rec = [t[keep].contiguous() for t in rec]
        if build_lk and rw.shape[0] > 0:
            rw = rw[keep].contiguous()
    co, cd = cell_grid(rec[0], max_dis)
    cell = (*build_cell_list(rec[0], co, cd, max_dis), co, cd)
    lkw = torch.zeros(4, dtype=torch.float64, device="cpu")
    if build_lk:
        lkw = lk_ball_weights.cpu().contiguous()
    dims_t = torch.tensor(dims, dtype=torch.int64, device="cpu")
    ins = (*rec, rw, on(probe_types), on(lj_t), lj_g, el_g, lkw, *map(on, cell))
    grids = _ops.build_grid(*ins, orig, dims_t, float(voxel_spacing), build_lk)
    del rec, rw, cell, co, cd, lj_t, lj_g, el_g, lkw, orig, ins
    typed = (probe_types.shape[0], *dims)
    return [g.view(tuple(dims) if i == 3 else typed) for i, g in enumerate(grids)]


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
    ps, ex = pose_stack, excluded_receptor_blocks
    if ps.n_poses != 1:
        raise ValueError("M2b grid construction supports exactly one pose")
    if len(set(ex)) != len(ex):
        raise ValueError("excluded_receptor_blocks must not contain duplicates")
    if any(b < 0 or b >= ps.max_n_blocks for b in ex):
        raise ValueError("excluded receptor block is out of range")
    if not (names := tuple(sorted(set(probe_atom_types)))):
        raise ValueError("at least one probe atom type is required")

    terms = None if _shared is None else (_shared.ljlk_term, _shared.elec_term)
    if terms is None or any(t is None for t in terms):
        terms = _setup_scoring_parameters(ps, param_db)
        if _shared is not None:
            _shared.ljlk_term, _shared.elec_term = terms
    rows = {a.name: i for i, a in enumerate(param_db.chemical.atom_types)}
    if unk := [n for n in names if n not in rows]:
        raise ValueError(f"unknown probe atom types: {unk}")
    pidx = torch.tensor([rows[n] for n in names], dtype=torch.int64, device="cpu")

    ref_w = lkw = None
    if build_lk_ball:
        lkt: LKBallEnergyTerm = _lk_ball_term(_shared, ps, param_db)
        wd, gen = GRID_LK_BALL_WATER_DISTANCE, _generate_reference_waters
        if _shared is not None:
            raw = _get_shared(_shared, "reference_waters", gen, ps, lkt)
            ref_w = _rescale_reference_waters(ps, raw, lkt, wd)
        else:
            ref_w = gen(ps, lkt, water_distance=wd)
        sfxn = score_function or beta2016_score_function(device=torch.device("cpu"))
        lkw = _score_weights(sfxn, LK_BALL_SCORE_TYPES, "cpu", torch.float64)

    lc, *rec, rw = _extract_ligand_and_receptor_atoms(
        ps, ligand_name3, ref_w, tuple(ex)
    )
    geom = compute_grid_geometry(lc, voxel_spacing, bbox_padding)
    dev, p = resolve_device(device), _pack_parameter_tensors(*terms)
    geom_args = (geom.origin, geom.dims, geom.voxel_spacing)
    grids = compute_receptor_grids(
        *rec, pidx, *geom_args, *p, receptor_waters=rw, lk_ball_weights=lkw, device=dev
    )
    gnames = _ALL_GRID_NAMES if build_lk_ball else _BASE_GRID_NAMES
    on = partial(_contiguous_on, dev)
    return GridSet(
        geom._map_tensors(on),
        names,
        on(pidx),
        **dict(zip(gnames, grids[: len(gnames)], strict=True)),
        lk_ball_enabled=build_lk_ball and bool(torch.any(lkw != 0)),
        lk_bridge_enabled=build_lk_ball and bool(torch.any(lkw[2:] != 0)),
        lk_ball_weights=on(lkw) if build_lk_ball else None,
    )
