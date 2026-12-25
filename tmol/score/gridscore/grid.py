"""Construction and serialization of rigid-receptor energy grids.

The serialized representation is a ``torch.save`` dictionary containing only
tensors and primitive Python values.  It is intended to be loaded by later GPU
interpolation stages without requiring the original ``PoseStack``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import cache, lru_cache, partial
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from tmol_core.scoring.elec import elec_global_columns, native_elec_global_parameters
from tmol_core.scoring.ljlk import (
    LJLK_GRID_TYPE_FIELDS,
    ljlk_global_columns,
    ljlk_type_columns,
)

from tmol.database import ParameterDatabase
from tmol.utility import resolve_device
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._standard_terms import ElecEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm
from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType

from ._common import _SharedReceptorTerms, build_cell_list, cell_grid
from .live_lk_ball import _generate_reference_waters, _rescale_reference_waters

DEFAULT_VOXEL_SPACING = 0.25
DEFAULT_BBOX_PADDING = 4.0
_SERIALIZATION_VERSION = 3
OUT_OF_BOUNDS_PENALTY = 50.0
GRID_LK_BALL_WATER_DISTANCE = 2.65
GRID_LK_BALL_FADE = 1.0
_FP8_E4M3_MAX = 448.0
_FP16_MAX = 65504.0
LOW_PRECISION_GRID_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
)
SUPPORTED_GRID_DTYPES = (
    torch.float32,
    torch.float64,
    *LOW_PRECISION_GRID_DTYPES,
)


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
        scales = (
            None
            if existing_scales is None
            else existing_scales.to(device=device, dtype=torch.float32).contiguous()
        )
        return coefficients.to(device=device).contiguous(), scales

    if existing_scales is not None:
        scale_shape = (-1, 1, 1, 1) if coefficients.dim() == 4 else (1, 1, 1)
        src = coefficients.to(dtype=torch.float32) * existing_scales.to(
            device=coefficients.device, dtype=torch.float32
        ).reshape(scale_shape)
    else:
        src = coefficients

    if target_dtype in (torch.float32, torch.float64):
        return src.to(device=device, dtype=target_dtype).contiguous(), None

    src_f32 = src.to(dtype=torch.float32)
    if target_dtype == torch.bfloat16:
        return src_f32.to(device=device, dtype=torch.bfloat16).contiguous(), None

    if target_dtype == torch.float16:
        if src_f32.numel() == 0 or float(src_f32.abs().max()) <= _FP16_MAX:
            return src_f32.to(device=device, dtype=torch.float16).contiguous(), None
        max_val = _FP16_MAX
    elif target_dtype == torch.float8_e4m3fn:
        max_val = _FP8_E4M3_MAX
    else:
        raise ValueError(f"unsupported grid_dtype: {target_dtype}")

    if src_f32.dim() == 4:
        max_abs = src_f32.abs().amax(dim=(1, 2, 3))
        scale_view = (-1, 1, 1, 1)
    elif src_f32.dim() == 3:
        max_abs = src_f32.abs().amax().reshape(1)
        scale_view = (1, 1, 1)
    else:
        raise ValueError(f"expected 3D or 4D grid coefficients, got {src_f32.dim()}D")

    scales = torch.where(max_abs > 0, max_abs / max_val, torch.ones_like(max_abs)).to(
        dtype=torch.float32
    )
    quantized = (
        (src_f32 / scales.reshape(scale_view))
        .clamp(-max_val, max_val)
        .to(device=device, dtype=target_dtype)
        .contiguous()
    )
    return quantized, scales.to(device=device, dtype=torch.float32).contiguous()


def xform_rep(rep: torch.Tensor) -> torch.Tensor:
    """Map raw fa_rep from ``[0, inf)`` to Rosetta's bounded representation."""
    return torch.pow(rep + 1, -0.25)


def ixform_rep(transformed_rep: torch.Tensor) -> torch.Tensor:
    """Invert Rosetta's fa_rep grid transform."""
    return torch.pow(transformed_rep, -4) - 1


_THOMAS_MIRROR_FACTORS: dict[
    tuple[int, torch.device], tuple[torch.Tensor, tuple[float, ...], tuple[float, ...]]
] = {}


def _thomas_mirror_factors(
    n: int, device: torch.device
) -> tuple[torch.Tensor, tuple[float, ...], tuple[float, ...]]:
    """Precompute O(n) Thomas LU factors for mirror-boundary cubic B-splines.

    Solves ``T c = 6 v`` where row ``k`` of ``T`` is ``[1, 4, 1]`` for interior
    nodes, ``[4, 2]`` at ``k = 0``, and ``[2, 4]`` at ``k = n - 1`` (Rosetta's
    mirror boundary ``c[-1] = c[1]``, ``c[n] = c[n-2]``).
    """
    key = (n, device)
    cached = _THOMAS_MIRROR_FACTORS.get(key)
    if cached is not None:
        return cached
    s, w, c_prime = _mirror_factor_rows(n)
    result = (
        torch.tensor(s, dtype=torch.float64, device=device),
        tuple(w),
        tuple(c_prime),
    )
    _THOMAS_MIRROR_FACTORS[key] = result
    return result


def _mirror_factor_rows(n: int) -> tuple[list[float], list[float], list[float]]:
    c_prime = [0.0] * n
    w = [0.0] * n
    s = [0.0] * n
    s[0] = 1.5
    c_prime[0] = 0.5
    for k in range(1, n):
        lk = 2.0 if k == n - 1 else 1.0
        uk = 0.0 if k == n - 1 else 1.0
        inv_d = 1.0 / (4.0 - lk * c_prime[k - 1])
        s[k] = 6.0 * inv_d
        w[k] = lk * inv_d
        c_prime[k] = uk * inv_d
    return s, w, c_prime


_MIRROR_SPLINE_INV_T: dict[tuple[int, torch.device], torch.Tensor] = {}
_GPU_GEMM_MAX_AXIS = 192


def _mirror_spline_inverse_t(n: int, device: torch.device) -> torch.Tensor:
    """Cached transpose of the mirror-boundary B-spline inverse, built in O(n^2) via Thomas."""
    key = (n, device)
    cached = _MIRROR_SPLINE_INV_T.get(key)
    if cached is not None:
        return cached
    cpu = torch.device("cpu")
    s, w, c_prime = _thomas_mirror_factors(n, cpu)
    inv = torch.eye(n, dtype=torch.float64, device=cpu)
    inv.mul_(s[:, None])
    for k in range(1, n):
        inv[k].add_(inv[k - 1], alpha=-w[k])
    for k in range(n - 2, -1, -1):
        inv[k].add_(inv[k + 1], alpha=-c_prime[k])
    inv_t = inv.T.contiguous().to(device)
    _MIRROR_SPLINE_INV_T[key] = inv_t
    return inv_t


@cache
def _has_triton_bspline() -> bool:
    try:
        from ._bspline_cuda import tl
    except (ImportError, AttributeError):
        return False
    return all(hasattr(tl, name) for name in ("cast", "split", "join"))


@lru_cache(maxsize=256)
def _cuda_factors(n: int, device_index: int) -> torch.Tensor:
    return torch.tensor(
        _mirror_factor_rows(n),
        dtype=torch.float64,
        device=torch.device("cuda", device_index),
    )


def _axis_factors(n: int, device: torch.device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(index):
        if not torch.cuda.is_current_stream_capturing():
            factors = _cuda_factors(n, index)
            factors.record_stream(torch.cuda.current_stream())
            return factors
        # Graph replay must not depend on an evictable cache entry. Scalar fills
        # embed the constants in the graph without a host-to-device transfer.
        factors = torch.empty((3, n), dtype=torch.float64, device=device)
        for row, values in zip(factors, _mirror_factor_rows(n), strict=True):
            for k, value in enumerate(values):
                row[k].fill_(value)
        return factors


def _solve_bspline_float64(coefficients: torch.Tensor) -> torch.Tensor:
    """Prefilter an owned FP64 buffer along the three spatial axes."""
    if (
        coefficients.is_cuda
        and coefficients.is_contiguous()
        and coefficients.dtype == torch.float64
        and _has_triton_bspline()
    ):
        from ._bspline_cuda import _solve_axis

        if coefficients.numel():
            for axis in (-3, -2, -1):
                n = coefficients.shape[axis]
                if n > 1:
                    factors = _axis_factors(n, coefficients.device)
                    _solve_axis(coefficients, factors, axis)
        return coefficients

    if coefficients.dtype != torch.float64:
        coefficients = coefficients.double()
    if 0 in coefficients.stride():
        coefficients = coefficients.contiguous()
    ndim = coefficients.ndim
    use_gpu_gemm = coefficients.device.type != "cpu"
    for axis in (ndim - 3, ndim - 2, ndim - 1):
        n = coefficients.shape[axis]
        if n <= 1:
            continue
        if use_gpu_gemm and n <= _GPU_GEMM_MAX_AXIS:
            inv_t = _mirror_spline_inverse_t(n, coefficients.device)
            coefficients = (coefficients.movedim(axis, -1) @ inv_t).movedim(-1, axis)
        else:
            s, w, c_prime = _thomas_mirror_factors(n, coefficients.device)
            shape = [1] * ndim
            shape[axis] = n
            coefficients.mul_(s.view(shape))
            slices = coefficients.unbind(axis)
            for k in range(1, n):
                slices[k].add_(slices[k - 1], alpha=-w[k])
            for k in range(n - 2, -1, -1):
                slices[k].add_(slices[k + 1], alpha=-c_prime[k])
    return coefficients


def compute_cubic_bspline_coefficients(values: torch.Tensor) -> torch.Tensor:
    """Compute separable cubic B-spline coefficients with mirror boundaries.

    The final three tensor axes are the spatial ``(x, y, z)`` axes. Leading
    axes, such as the grid atom-type axis, index independent grids. Runs on the
    device of ``values`` (float64 internally, cast back) via an exact separable
    mirror-boundary tridiagonal solver, and does not preserve autograd.
    """
    return _spline_coefficients(values)


def _spline_coefficients(values: torch.Tensor) -> torch.Tensor:
    if values.ndim < 3:
        raise ValueError("grid values must have at least three dimensions")
    if any(size <= 0 for size in values.shape[-3:]):
        raise ValueError("spatial grid dimensions must be positive")

    need_copy = (
        values.device.type == "cpu"
        or (values.is_cuda and _has_triton_bspline())
        or all(size <= 1 for size in values.shape[-3:])
        or any(size > _GPU_GEMM_MAX_AXIS for size in values.shape[-3:])
    )
    coefficients = values.detach().to(
        dtype=torch.float64,
        copy=need_copy,
        memory_format=(
            torch.contiguous_format if values.is_cuda else torch.preserve_format
        ),
    )
    coefficients = _solve_bspline_float64(coefficients)
    return coefficients.contiguous().to(values.dtype)


@dataclass(frozen=True)
class GridGeometry:
    """Cubic grid geometry with zero-based tensor indices."""

    origin: torch.Tensor
    dims: tuple[int, int, int]
    voxel_spacing: float
    ligand_com: torch.Tensor
    max_radius: float

    def __post_init__(self):
        if len(self.dims) != 3 or any(dim <= 0 for dim in self.dims):
            raise ValueError("dims must contain three positive integers")
        if self.voxel_spacing <= 0:
            raise ValueError("voxel_spacing must be positive")

    def cartesian_from_zero_based_index(
        self, index: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Return the Cartesian position of a zero-based ``(x, y, z)`` node."""
        index_tensor = torch.as_tensor(
            index, dtype=self.origin.dtype, device=self.origin.device
        )
        return self.origin + self.voxel_spacing * index_tensor

    def zero_based_index_from_cartesian(self, xyz: torch.Tensor) -> torch.Tensor:
        """Return the continuous zero-based grid index of a Cartesian point."""
        return (xyz - self.origin) / self.voxel_spacing

    def as_dict(self) -> dict:
        return {
            "origin": self.origin,
            "dims": self.dims,
            "voxel_spacing": self.voxel_spacing,
            "ligand_com": self.ligand_com,
            "max_radius": self.max_radius,
        }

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
    """All grids and metadata needed by later rigid-receptor scoring stages.

    ``fa_rep`` is stored transformed. ``fa_atr``, ``fa_sol``, and ``fa_elec``
    are raw. The corresponding ``*_coeffs`` tensors hold mirror-boundary cubic
    B-spline coefficients. The LK-ball fields contain Rosetta's single
    weighted gridded aggregate when built.
    """

    geometry: GridGeometry
    atom_type_names: tuple[str, ...]
    atom_type_indices: torch.Tensor
    fa_atr: torch.Tensor
    fa_rep: torch.Tensor
    fa_sol: torch.Tensor
    fa_elec: torch.Tensor
    lk_ball: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_water: torch.Tensor | None = field(default=None, kw_only=True)
    lk_bridge: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_enabled: bool = field(default=False, kw_only=True)
    lk_bridge_enabled: bool = field(default=False, kw_only=True)
    # The LK-ball weights folded into the gridded aggregate, in
    # LK_BALL_SCORE_TYPES order; scoring must use these same weights.
    lk_ball_weights: torch.Tensor | None = field(default=None, kw_only=True)
    fa_atr_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    fa_rep_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    fa_sol_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    fa_elec_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_water_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    lk_bridge_coeffs: torch.Tensor | None = field(default=None, kw_only=True)
    fa_atr_scales: torch.Tensor | None = field(default=None, kw_only=True)
    fa_rep_scales: torch.Tensor | None = field(default=None, kw_only=True)
    fa_sol_scales: torch.Tensor | None = field(default=None, kw_only=True)
    fa_elec_scales: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_scales: torch.Tensor | None = field(default=None, kw_only=True)
    lk_ball_water_scales: torch.Tensor | None = field(default=None, kw_only=True)
    lk_bridge_scales: torch.Tensor | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.atom_type_indices.shape != (len(self.atom_type_names),):
            raise ValueError("atom_type_indices must have one entry per grid type")

        lk_fields = (
            ("lk_ball", "lk_ball_coeffs"),
            ("lk_ball_water", "lk_ball_water_coeffs"),
            ("lk_bridge", "lk_bridge_coeffs"),
        )
        lk_present = [getattr(self, name) is not None for name, _ in lk_fields]
        if any(lk_present) and not all(lk_present):
            raise ValueError("all three LK-ball grid families must be present together")

        all_fields = [
            ("fa_atr", "fa_atr_coeffs"),
            ("fa_rep", "fa_rep_coeffs"),
            ("fa_sol", "fa_sol_coeffs"),
            ("fa_elec", "fa_elec_coeffs"),
        ]
        for grid_name, coefficient_name in lk_fields:
            grid = getattr(self, grid_name)
            if grid is None:
                if getattr(self, coefficient_name) is not None:
                    raise ValueError(f"{coefficient_name} requires {grid_name}")
                continue
            all_fields.append((grid_name, coefficient_name))

        # Batch missing coefficient solves across grids sharing device, dtype,
        # and spatial dimensions so the separable Thomas pass launches once.
        pending: dict[
            tuple[torch.device, torch.dtype, tuple[int, int, int]],
            list[tuple[str, torch.Tensor]],
        ] = {}
        for grid_name, coefficient_name in all_fields:
            grid = getattr(self, grid_name)
            coefficients = getattr(self, coefficient_name)
            if coefficients is not None:
                # Only the coefficients are interpolated, so they may sit on
                # another device than the values they were fitted to.
                if coefficients.shape != grid.shape:
                    raise ValueError(f"{coefficient_name} must match {grid_name} shape")
                continue
            if grid.ndim < 3:
                raise ValueError("grid values must have at least three dimensions")
            if any(size <= 0 for size in grid.shape[-3:]):
                raise ValueError("spatial grid dimensions must be positive")
            key = (grid.device, grid.dtype, tuple(grid.shape[-3:]))
            if key not in pending:
                pending[key] = []
            pending[key].append((coefficient_name, grid))

        for (device, dtype, spatial), items in pending.items():
            # Batching all grids into one float64 tensor amortizes Python loop
            # overhead for CPU Thomas; on GPU, process one grid at a time
            # to bound peak workspace.
            if len(items) == 1 or device.type != "cpu":
                for coefficient_name, grid in items:
                    object.__setattr__(
                        self, coefficient_name, _spline_coefficients(grid)
                    )
                continue
            chunks = [
                grid.detach().to(dtype=torch.float64).reshape(-1, *spatial)
                for _, grid in items
            ]
            sizes = [chunk.shape[0] for chunk in chunks]
            batched = torch.cat(chunks, dim=0)
            batched = _solve_bspline_float64(batched)
            batched = batched.to(dtype)
            for (coefficient_name, grid), coeff in zip(
                items, torch.split(batched, sizes, dim=0), strict=True
            ):
                object.__setattr__(
                    self, coefficient_name, coeff.reshape(grid.shape).contiguous()
                )

    @property
    def atom_type_to_grid(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.atom_type_names)}

    @property
    def fa_lk(self) -> torch.Tensor:
        """Alias for the fa_sol grid computed by the isotropic LK potential."""
        return self.fa_sol

    def save(self, path: str | os.PathLike) -> None:
        """Serialize grids and geometry as a versioned ``torch.save`` dictionary."""
        state = {
            "version": _SERIALIZATION_VERSION,
            "geometry": self.geometry.as_dict(),
            "atom_type_names": self.atom_type_names,
            "atom_type_indices": self.atom_type_indices,
            "atom_type_to_grid": self.atom_type_to_grid,
            "fa_atr": self.fa_atr,
            "fa_rep": self.fa_rep,
            "fa_sol": self.fa_sol,
            "fa_elec": self.fa_elec,
            "fa_atr_coeffs": self.fa_atr_coeffs,
            "fa_rep_coeffs": self.fa_rep_coeffs,
            "fa_sol_coeffs": self.fa_sol_coeffs,
            "fa_elec_coeffs": self.fa_elec_coeffs,
            "lk_ball": self.lk_ball,
            "lk_ball_water": self.lk_ball_water,
            "lk_bridge": self.lk_bridge,
            "lk_ball_enabled": self.lk_ball_enabled,
            "lk_bridge_enabled": self.lk_bridge_enabled,
            "lk_ball_weights": self.lk_ball_weights,
            "lk_ball_coeffs": self.lk_ball_coeffs,
            "lk_ball_water_coeffs": self.lk_ball_water_coeffs,
            "lk_bridge_coeffs": self.lk_bridge_coeffs,
            "fa_atr_scales": self.fa_atr_scales,
            "fa_rep_scales": self.fa_rep_scales,
            "fa_sol_scales": self.fa_sol_scales,
            "fa_elec_scales": self.fa_elec_scales,
            "lk_ball_scales": self.lk_ball_scales,
            "lk_ball_water_scales": self.lk_ball_water_scales,
            "lk_bridge_scales": self.lk_bridge_scales,
        }
        torch.save(state, Path(path))

    @classmethod
    def load(
        cls,
        path: str | os.PathLike,
        *,
        device: str | torch.device | None = None,
    ) -> "GridSet":
        """Load a grid file produced by :meth:`save`."""
        state = torch.load(
            Path(path), map_location=resolve_device(device), weights_only=True
        )
        if state.get("version") != _SERIALIZATION_VERSION:
            raise ValueError(
                f"unsupported grid serialization version: {state.get('version')}"
            )
        atom_type_names = tuple(state["atom_type_names"])
        expected_map = {name: index for index, name in enumerate(atom_type_names)}
        if state["atom_type_to_grid"] != expected_map:
            raise ValueError("serialized atom_type_to_grid is inconsistent")

        geometry = GridGeometry.from_dict(state["geometry"])
        return cls(
            geometry=geometry,
            atom_type_names=atom_type_names,
            atom_type_indices=state["atom_type_indices"],
            fa_atr=state["fa_atr"],
            fa_rep=state["fa_rep"],
            fa_sol=state["fa_sol"],
            fa_elec=state["fa_elec"],
            fa_atr_coeffs=state.get("fa_atr_coeffs"),
            fa_rep_coeffs=state.get("fa_rep_coeffs"),
            fa_sol_coeffs=state.get("fa_sol_coeffs"),
            fa_elec_coeffs=state.get("fa_elec_coeffs"),
            lk_ball=state["lk_ball"],
            lk_ball_water=state["lk_ball_water"],
            lk_bridge=state["lk_bridge"],
            lk_ball_enabled=bool(state.get("lk_ball_enabled", False)),
            lk_bridge_enabled=bool(state.get("lk_bridge_enabled", False)),
            lk_ball_weights=state.get("lk_ball_weights"),
            lk_ball_coeffs=state.get("lk_ball_coeffs"),
            lk_ball_water_coeffs=state.get("lk_ball_water_coeffs"),
            lk_bridge_coeffs=state.get("lk_bridge_coeffs"),
            fa_atr_scales=state.get("fa_atr_scales"),
            fa_rep_scales=state.get("fa_rep_scales"),
            fa_sol_scales=state.get("fa_sol_scales"),
            fa_elec_scales=state.get("fa_elec_scales"),
            lk_ball_scales=state.get("lk_ball_scales"),
            lk_ball_water_scales=state.get("lk_ball_water_scales"),
            lk_bridge_scales=state.get("lk_bridge_scales"),
        )

    @property
    def has_coeff_scales(self) -> bool:
        """Whether any spline coefficient grid carries per-grid dequantization scales."""
        return any(
            getattr(self, name) is not None
            for name in (
                "fa_atr_scales",
                "fa_rep_scales",
                "fa_sol_scales",
                "fa_elec_scales",
                "lk_ball_scales",
                "lk_ball_water_scales",
                "lk_bridge_scales",
            )
        )

    @property
    def coeff_nbytes(self) -> int:
        """Total byte footprint of spline coefficient grids and any per-grid scales."""
        total = 0
        for name in (
            "fa_atr_coeffs",
            "fa_rep_coeffs",
            "fa_sol_coeffs",
            "fa_elec_coeffs",
            "lk_ball_coeffs",
            "lk_ball_water_coeffs",
            "lk_bridge_coeffs",
            "fa_atr_scales",
            "fa_rep_scales",
            "fa_sol_scales",
            "fa_elec_scales",
            "lk_ball_scales",
            "lk_ball_water_scales",
            "lk_bridge_scales",
        ):
            tensor = getattr(self, name)
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def on(
        self,
        *,
        grid_dtype: torch.dtype | None = None,
        dtype: torch.dtype | None = None,
        device: str | torch.device | None = None,
    ) -> "GridSet":
        """``to(device, dtype, grid_dtype=...)``, computed once per target and cached.

        Lets every backend that shares this ``GridSet`` share one device copy.
        """
        cache = self.__dict__.setdefault("_device_copies", {})
        device = resolve_device(device)
        dtype = torch.get_default_dtype() if dtype is None else dtype
        key = (device, dtype, grid_dtype)
        if key not in cache:
            cache[key] = self.to(device, dtype, grid_dtype=grid_dtype)
        return cache[key]

    def to(
        self,
        device: str | torch.device,
        dtype: torch.dtype | None = None,
        *,
        grid_dtype: torch.dtype | None = None,
    ) -> "GridSet":
        """Return a copy of this grid set on ``device`` for interpolation."""
        device = torch.device(device)
        if grid_dtype is not None and grid_dtype not in SUPPORTED_GRID_DTYPES:
            raise ValueError(
                f"grid_dtype must be one of {SUPPORTED_GRID_DTYPES}, got {grid_dtype}"
            )
        effective_compute_dtype = self.geometry.origin.dtype if dtype is None else dtype
        if grid_dtype is None:
            if (
                self.fa_atr_coeffs is not None
                and self.fa_atr_coeffs.dtype in LOW_PRECISION_GRID_DTYPES
                and effective_compute_dtype == torch.float32
            ):
                target_grid_dtype = self.fa_atr_coeffs.dtype
            else:
                target_grid_dtype = effective_compute_dtype
        else:
            if (
                grid_dtype in LOW_PRECISION_GRID_DTYPES
                and effective_compute_dtype != torch.float32
            ):
                raise ValueError(
                    f"low-precision grid_dtype={grid_dtype} requires float32 compute dtype, "
                    f"got {effective_compute_dtype}"
                )
            target_grid_dtype = grid_dtype

        def move(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            target_dtype = dtype if value.dtype.is_floating_point else value.dtype
            return value.to(device=device, dtype=target_dtype)

        def move_coeffs(
            coeffs: torch.Tensor | None, scales: torch.Tensor | None
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            return _quantize_grid_coefficients(
                coeffs,
                scales,
                device=device,
                target_dtype=target_grid_dtype,
            )

        fa_atr_coeffs, fa_atr_scales = move_coeffs(
            self.fa_atr_coeffs, self.fa_atr_scales
        )
        fa_rep_coeffs, fa_rep_scales = move_coeffs(
            self.fa_rep_coeffs, self.fa_rep_scales
        )
        fa_sol_coeffs, fa_sol_scales = move_coeffs(
            self.fa_sol_coeffs, self.fa_sol_scales
        )
        fa_elec_coeffs, fa_elec_scales = move_coeffs(
            self.fa_elec_coeffs, self.fa_elec_scales
        )
        lk_ball_coeffs, lk_ball_scales = move_coeffs(
            self.lk_ball_coeffs, self.lk_ball_scales
        )
        lk_ball_water_coeffs, lk_ball_water_scales = move_coeffs(
            self.lk_ball_water_coeffs, self.lk_ball_water_scales
        )
        lk_bridge_coeffs, lk_bridge_scales = move_coeffs(
            self.lk_bridge_coeffs, self.lk_bridge_scales
        )

        geometry = GridGeometry(
            origin=move(self.geometry.origin),
            dims=self.geometry.dims,
            voxel_spacing=self.geometry.voxel_spacing,
            ligand_com=move(self.geometry.ligand_com),
            max_radius=self.geometry.max_radius,
        )
        return GridSet(
            geometry=geometry,
            atom_type_names=self.atom_type_names,
            atom_type_indices=move(self.atom_type_indices),
            # Only the spline coefficients are interpolated; the sampled
            # values are kept where they are, for serialization.
            fa_atr=self.fa_atr,
            fa_rep=self.fa_rep,
            fa_sol=self.fa_sol,
            fa_elec=self.fa_elec,
            fa_atr_coeffs=fa_atr_coeffs,
            fa_rep_coeffs=fa_rep_coeffs,
            fa_sol_coeffs=fa_sol_coeffs,
            fa_elec_coeffs=fa_elec_coeffs,
            fa_atr_scales=fa_atr_scales,
            fa_rep_scales=fa_rep_scales,
            fa_sol_scales=fa_sol_scales,
            fa_elec_scales=fa_elec_scales,
            lk_ball=self.lk_ball,
            lk_ball_water=self.lk_ball_water,
            lk_bridge=self.lk_bridge,
            lk_ball_enabled=self.lk_ball_enabled,
            lk_bridge_enabled=self.lk_bridge_enabled,
            lk_ball_weights=move(self.lk_ball_weights),
            lk_ball_coeffs=lk_ball_coeffs,
            lk_ball_water_coeffs=lk_ball_water_coeffs,
            lk_bridge_coeffs=lk_bridge_coeffs,
            lk_ball_scales=lk_ball_scales,
            lk_ball_water_scales=lk_ball_water_scales,
            lk_bridge_scales=lk_bridge_scales,
        )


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


def compute_grid_geometry(
    ligand_coords: torch.Tensor,
    voxel_spacing: float = DEFAULT_VOXEL_SPACING,
    bbox_padding: float = DEFAULT_BBOX_PADDING,
) -> GridGeometry:
    """Compute the exact M2 ligand-centered cubic grid geometry.

    The geometry is a handful of scalars, so it is derived on the CPU whatever
    device the ligand coordinates are on.
    """
    if ligand_coords.shape[0] == 0:
        raise ValueError("at least one ligand atom is required")
    if not ligand_coords.dtype.is_floating_point:
        raise TypeError("ligand_coords must have a floating-point dtype")

    ligand_coords = ligand_coords.detach().to(device="cpu", dtype=torch.float64)
    ligand_com = torch.mean(ligand_coords, dim=0)
    measured_radius = torch.linalg.vector_norm(ligand_coords - ligand_com, dim=1).max()
    max_radius = max(float(measured_radius), 1.5 * bbox_padding)
    half_extent = max_radius + bbox_padding
    origin = ligand_com - half_extent
    dim = math.ceil(2 * half_extent / voxel_spacing)
    return GridGeometry(
        origin=origin,
        dims=(dim, dim, dim),
        voxel_spacing=float(voxel_spacing),
        ligand_com=ligand_com,
        max_radius=max_radius,
    )


def probe_atom_types_from_name3(
    pose_stack: PoseStack, ligand_name3: str = "LG1"
) -> tuple[str, ...]:
    """Return the sorted unique chemical atom types in matching ligand blocks."""
    names = set()
    pbt = pose_stack.packed_block_types
    for block_type_index in pose_stack.block_type_ind.reshape(-1).tolist():
        if block_type_index < 0:
            continue
        block_type = pbt.active_block_types[block_type_index]
        if block_type.name3 == ligand_name3:
            names.update(atom.atom_type for atom in block_type.atoms)
    if not names:
        raise ValueError(f"no ligand block type with name3={ligand_name3!r}")
    return tuple(sorted(names))


def _setup_scoring_parameters(
    pose_stack: PoseStack, param_db: ParameterDatabase
) -> tuple[LJLKEnergyTerm, ElecEnergyTerm]:
    # The terms annotate the pose's PackedBlockTypes, so they share its device.
    device = pose_stack.device
    ljlk_term = LJLKEnergyTerm(param_db, device=device)
    elec_term = ElecEnergyTerm(param_db, device=device)
    ljlk_term.setup_packed_block_types(pose_stack.packed_block_types)
    elec_term.setup_packed_block_types(pose_stack.packed_block_types)
    return ljlk_term, elec_term


def _pack_parameter_tensors(
    ljlk_term: LJLKEnergyTerm, elec_term: ElecEnergyTerm
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.stack(
            [getattr(ljlk_term.type_params, name) for name in LJLK_GRID_TYPE_FIELDS],
            dim=1,
        ).double(),
        torch.stack(ljlk_global_columns(ljlk_term.global_params), dim=1).double(),
        torch.stack(elec_global_columns(elec_term.global_params)).double(),
    )


def _extract_ligand_and_receptor_atoms(
    pose_stack: PoseStack,
    ligand_name3: str,
    reference_waters: torch.Tensor | None = None,
    excluded_receptor_blocks: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    pbt = pose_stack.packed_block_types
    device = pose_stack.device
    block_types = pose_stack.block_type_ind64[0]
    block_is_real = block_types >= 0
    safe_types = block_types.clamp(min=0)

    # Atom selection in block-major, then atom order: the order the per-block
    # loop this replaces produced, which the grids' fp64 equivalence depends on.
    n_atoms = torch.where(block_is_real, pbt.n_atoms[safe_types], 0)
    atom_index = torch.arange(pbt.max_n_atoms, dtype=torch.int64, device=device)
    atom_is_real = atom_index[None, :] < n_atoms[:, None]

    is_ligand_type = torch.tensor(
        [bt.name3 == ligand_name3 for bt in pbt.active_block_types],
        dtype=torch.bool,
        device=device,
    )
    block_is_ligand = block_is_real & is_ligand_type[safe_types]
    block_is_excluded = torch.zeros_like(block_is_real)
    if excluded_receptor_blocks:
        block_is_excluded[list(excluded_receptor_blocks)] = True
    # A ligand block stays ligand even when also excluded.
    block_is_receptor = block_is_real & ~block_is_ligand & ~block_is_excluded

    offsets = pose_stack.block_coord_offset64[0]
    coords = pose_stack.coords[0]

    ligand_blocks, ligand_atoms = (atom_is_real & block_is_ligand[:, None]).nonzero(
        as_tuple=True
    )
    if ligand_blocks.numel() == 0:
        raise ValueError(f"no ligand block with name3={ligand_name3!r} in pose")
    receptor_blocks, receptor_atoms = (
        atom_is_real & block_is_receptor[:, None]
    ).nonzero(as_tuple=True)
    if receptor_blocks.numel() == 0:
        raise ValueError("pose contains no receptor atoms")

    receptor_types = safe_types[receptor_blocks]
    receptor_slots = offsets[receptor_blocks] + receptor_atoms
    return (
        coords[offsets[ligand_blocks] + ligand_atoms]
        .detach()
        .to(dtype=torch.float64)
        .contiguous(),
        coords[receptor_slots].detach().to(dtype=torch.float64).contiguous(),
        pbt.atom_types[receptor_types, receptor_atoms].to(torch.int64).contiguous(),
        pbt.elec_partial_charge[receptor_types, receptor_atoms]
        .detach()
        .to(dtype=torch.float64)
        .contiguous(),
        (
            reference_waters[receptor_slots]
            .detach()
            .to(dtype=torch.float64)
            .contiguous()
            if reference_waters is not None
            else None
        ),
    )


def _contiguous_on(device: torch.device, tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().to(device, non_blocking=device.type == "cuda")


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
    """Receptor-vs-probe grids on ``device``: ``[fa_atr, fa_rep, fa_sol, fa_elec]``
    plus ``[lk_ball, lk_ball_water, lk_bridge]`` when ``lk_ball_weights`` is given.
    LK-Ball requires four water slots per receptor atom, padded with NaNs.

    ``fa_rep`` is transformed, typed grids are ``[probe, x, y, z]``. Inputs are
    CPU tensors (float32 or float64 coordinates and charges, int64 types); a CSR
    cell list over the receptor atoms bounds the neighbor search on the device.
    """
    from .potentials.compiled import build_grid as build_grid_op

    device = torch.device(device)
    # Derive each type's coefficients once, in the precision used by the grids.
    fields = dict(zip(LJLK_GRID_TYPE_FIELDS, ljlk_type_params.unbind(1), strict=True))
    fields["is_hydrogen"] = torch.zeros_like(fields["lj_radius"])  # unused by grids
    ljlk_type_params = torch.stack(ljlk_type_columns(fields, torch.sqrt), dim=1)
    elec_global_params = torch.from_numpy(
        native_elec_global_parameters(
            elec_global_params.cpu(),
            dtype=np.float32 if receptor_coords.dtype == torch.float32 else np.float64,
        )
    )
    max_dis = float(max(ljlk_global_params[0, 0], elec_global_params[0, 4]))
    cell_origin, cell_dims = cell_grid(receptor_coords, max_dis)
    cell_offsets, cell_indices = build_cell_list(
        receptor_coords, cell_origin, cell_dims, max_dis
    )
    build_lk_ball = lk_ball_weights is not None
    if not build_lk_ball or receptor_waters is None:
        receptor_waters = receptor_coords.new_empty((0, 4, 3), device=device)
    if lk_ball_weights is None:
        lk_ball_weights = torch.zeros(4, dtype=torch.float64)
    on = partial(_contiguous_on, device)
    # The op dereferences these on the host to fill by-value parameter structs,
    # so they must stay on the CPU whatever device the grids are built on.
    host = lambda t: t.cpu().contiguous()  # noqa: E731
    grids = build_grid_op(
        on(receptor_coords),
        on(receptor_types),
        on(receptor_charges),
        on(receptor_waters),
        on(probe_types),
        on(ljlk_type_params),
        host(ljlk_global_params),
        elec_global_params,
        host(lk_ball_weights),
        on(cell_offsets),
        on(cell_indices),
        on(cell_origin),
        on(cell_dims),
        on(origin),
        torch.tensor(dims, dtype=torch.int64),
        float(voxel_spacing),
        build_lk_ball,
    )
    typed = (probe_types.shape[0], *dims)
    shapes = [typed] * 3 + [tuple(dims)] + [typed] * 3
    return [grid.view(shape) for grid, shape in zip(grids, shapes)]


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
    """Build beta16 all-atom grids and optional Rosetta-style LK-ball grids.

    The grids are computed (and spline-prefiltered) on ``device``.

    Probe atom-type names are deduplicated and sorted, making the grid-to-type
    mapping deterministic even when the caller passes a set.
    """
    if pose_stack.n_poses != 1:
        raise ValueError("M2b grid construction supports exactly one pose")
    if len(set(excluded_receptor_blocks)) != len(excluded_receptor_blocks):
        raise ValueError("excluded_receptor_blocks must not contain duplicates")
    if any(
        block < 0 or block >= pose_stack.max_n_blocks
        for block in excluded_receptor_blocks
    ):
        raise ValueError("excluded receptor block is out of range")
    atom_type_names = tuple(sorted(set(probe_atom_types)))
    if not atom_type_names:
        raise ValueError("at least one probe atom type is required")

    if (
        _shared is not None
        and _shared.ljlk_term is not None
        and _shared.elec_term is not None
    ):
        ljlk_term, elec_term = _shared.ljlk_term, _shared.elec_term
    else:
        ljlk_term, elec_term = _setup_scoring_parameters(pose_stack, param_db)
        if _shared is not None:
            _shared.ljlk_term = ljlk_term
            _shared.elec_term = elec_term
    # Type parameter rows follow the scoring database's atom type order.
    type_rows = {atom.name: i for i, atom in enumerate(param_db.chemical.atom_types)}
    unknown = [name for name in atom_type_names if name not in type_rows]
    if unknown:
        raise ValueError(f"unknown probe atom types: {unknown}")
    probe_atom_type_indices = torch.tensor(
        [type_rows[name] for name in atom_type_names], dtype=torch.int64
    )

    reference_waters = lk_ball_weights = None
    if build_lk_ball:
        if _shared is not None and _shared.lk_ball_term is not None:
            lk_ball_term = _shared.lk_ball_term
        else:
            lk_ball_term = LKBallEnergyTerm(param_db, device=pose_stack.device)
            lk_ball_term.setup_packed_block_types(pose_stack.packed_block_types)
            if _shared is not None:
                _shared.lk_ball_term = lk_ball_term
        if _shared is not None:
            if _shared.reference_waters is None:
                _shared.reference_waters = _generate_reference_waters(
                    pose_stack, lk_ball_term
                )
            reference_waters = _rescale_reference_waters(
                pose_stack,
                _shared.reference_waters,
                lk_ball_term,
                GRID_LK_BALL_WATER_DISTANCE,
            )
        else:
            reference_waters = _generate_reference_waters(
                pose_stack,
                lk_ball_term,
                water_distance=GRID_LK_BALL_WATER_DISTANCE,
            )
        if score_function is None:
            score_function = beta2016_score_function(device=torch.device("cpu"))
        lk_ball_weights = torch.stack(
            [score_function.get_weight(t) for t in LK_BALL_SCORE_TYPES]
        ).to(dtype=torch.float64, device="cpu")
    (
        ligand_coords,
        receptor_coords,
        receptor_types,
        receptor_charges,
        receptor_waters,
    ) = _extract_ligand_and_receptor_atoms(
        pose_stack,
        ligand_name3,
        reference_waters,
        tuple(excluded_receptor_blocks),
    )
    geometry = compute_grid_geometry(ligand_coords, voxel_spacing, bbox_padding)
    ljlk_type_params, ljlk_global_params, elec_global_params = _pack_parameter_tensors(
        ljlk_term, elec_term
    )

    device = resolve_device(device)
    fa_atr, fa_rep, fa_sol, fa_elec, *lk = compute_receptor_grids(
        receptor_coords,
        receptor_types,
        receptor_charges,
        probe_atom_type_indices,
        geometry.origin,
        geometry.dims,
        geometry.voxel_spacing,
        ljlk_type_params,
        ljlk_global_params,
        elec_global_params,
        receptor_waters=receptor_waters,
        lk_ball_weights=lk_ball_weights,
        device=device,
    )
    lk_ball, lk_ball_water, lk_bridge = lk if build_lk_ball else (None,) * 3
    lk_ball_enabled = build_lk_ball and bool(torch.any(lk_ball_weights != 0))
    lk_bridge_enabled = build_lk_ball and bool(torch.any(lk_ball_weights[2:] != 0))
    on = partial(_contiguous_on, device)
    geometry = GridGeometry(
        origin=on(geometry.origin),
        dims=geometry.dims,
        voxel_spacing=geometry.voxel_spacing,
        ligand_com=on(geometry.ligand_com),
        max_radius=geometry.max_radius,
    )
    return GridSet(
        geometry=geometry,
        atom_type_names=atom_type_names,
        atom_type_indices=on(probe_atom_type_indices),
        fa_atr=fa_atr,
        fa_rep=fa_rep,
        fa_sol=fa_sol,
        fa_elec=fa_elec,
        lk_ball=lk_ball,
        lk_ball_water=lk_ball_water,
        lk_bridge=lk_bridge,
        lk_ball_enabled=lk_ball_enabled,
        lk_bridge_enabled=lk_bridge_enabled,
        lk_ball_weights=on(lk_ball_weights) if build_lk_ball else None,
    )
