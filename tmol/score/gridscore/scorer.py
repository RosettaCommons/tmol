"""Scoring of ligand pose batches against a rigid receptor.

The receptor enters through precomputed B-spline grids (``fa_atr``, ``fa_rep``,
``fa_sol``, ``fa_elec`` and, optionally, Rosetta's gridded LK-ball) plus live
hbond / LK-ball / ligand-intramolecular terms. :class:`GridScorer` builds every
per-ligand tensor once, so an evaluation allocates only its outputs and has no
host synchronisation or host-to-device copy: it can be captured in a CUDA graph.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import torch

from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType

from ._common import _AnalyticScore, validate_ligand_coords as _validate_ligand_coords
from .grid import (
    GRID_LK_BALL_FADE,
    GRID_LK_BALL_WATER_DISTANCE,
    GRID_SCORE_TYPES,
    LK_BALL_SCORE_TYPES,
    LOW_PRECISION_GRID_DTYPES,
    OUT_OF_BOUNDS_PENALTY,
    GridSet,
    ixform_rep,
)
from .live_hbond import (
    LiveHBondData,
    _live_hbond_energy_op,
    _live_hbond_op,
    score_ligand_hbond,
    score_ligand_hbond_with_gradients,
)
from .live_ligand_intra import (
    LiveLigandIntraData,
    _evaluate_ligand_intra,
    _intra_scorer,
)
from .live_lk_ball import (
    LiveLKBallData,
    _live_lk_ball_energy_op,
    _live_lk_ball_op,
    score_ligand_lk_ball,
    score_ligand_lk_ball_with_gradients,
)
from .potentials.compiled import (
    grid_score_atoms,
    grid_score_atoms_energy,
    grid_score_atoms_energy_scaled,
    grid_score_atoms_scaled,
    grid_score_waters,
    grid_score_waters_energy,
    grid_score_waters_energy_packed,
    grid_score_waters_energy_scaled,
    grid_score_waters_packed,
    grid_score_waters_scaled,
    interpolate_with_derivatives,
    interpolate_with_derivatives_scaled,
)

_NULLCONTEXT = nullcontext()
_REP_WEIGHT_INDEX = GRID_SCORE_TYPES.index(ScoreType.fa_ljrep)


class _Interpolation(torch.autograd.Function):
    """Autograd bridge for the compiled value-and-spatial-derivative kernel."""

    @staticmethod
    def forward(ctx, coefficients, indices, grid_indices):
        values, derivatives, penalties, penalty_derivatives = (
            interpolate_with_derivatives(
                coefficients.contiguous(),
                indices.contiguous(),
                grid_indices.contiguous(),
                OUT_OF_BOUNDS_PENALTY,
            )
        )
        ctx.save_for_backward(derivatives, penalty_derivatives)
        return values, penalties

    @staticmethod
    def backward(ctx, grad_values, grad_penalties):
        derivatives, penalty_derivatives = ctx.saved_tensors
        grad = torch.zeros_like(derivatives)
        if grad_values is not None:
            grad.add_(derivatives * grad_values[:, None])
        if grad_penalties is not None:
            grad.add_(penalty_derivatives * grad_penalties[:, None])
        return None, grad, None


def interpolate_grid(
    coefficients: torch.Tensor,
    indices: torch.Tensor,
    grid_indices: torch.Tensor,
    penalty: bool = False,
):
    """Boundary-clamped tricubic B-spline values at zero-based ``indices``.

    Differentiable with respect to ``indices``. With ``penalty=True`` returns
    ``(values, out_of_bounds_penalties)``.
    """
    values, penalties = _Interpolation.apply(coefficients, indices, grid_indices)
    return (values, penalties) if penalty else values


class GridScorer:
    """Energy and analytic Cartesian gradient of ligand pose batches."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(
        self,
        grids: GridSet,
        ligand_atom_types: Sequence[str],
        ligand_charges: torch.Tensor,
        *,
        score_function: ScoreFunction | None = None,
        live_hbond: LiveHBondData | None = None,
        live_lk_ball: LiveLKBallData | None = None,
        live_ligand_intra: LiveLigandIntraData | None = None,
        grid_atoms: torch.Tensor | None = None,
        grid_dtype: torch.dtype | None = None,
        lk_ball_grid: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        device = torch.empty(0, device=device).device
        dtype = torch.get_default_dtype() if dtype is None else dtype
        self.grids = grids.on(device=device, dtype=dtype, grid_dtype=grid_dtype)
        self.grid_dtype = self.grids.fa_atr_coeffs.dtype
        self._empty_scale = torch.empty(0, dtype=torch.float32, device=device)
        self.live_hbond = live_hbond and live_hbond.to(device, dtype)
        self.live_lk_ball = live_lk_ball and live_lk_ball.to(device, dtype)
        self.live_ligand_intra = live_ligand_intra and live_ligand_intra.to(
            device, dtype, score_function=score_function
        )
        self.lk_ball_grid = lk_ball_grid
        if lk_ball_grid and self.live_lk_ball is None:
            raise ValueError("gridded LK-ball requires the ligand water topology")
        self._grid_atoms = None if grid_atoms is None else grid_atoms.to(device)

        to_grid = grids.atom_type_to_grid
        if any(name not in to_grid for name in ligand_atom_types):
            raise ValueError("ligand atom types are absent from the grid")
        self._grid_index = torch.tensor(
            [to_grid[name] for name in ligand_atom_types],
            dtype=torch.int64,
            device=device,
        )
        self._charges = ligand_charges.to(device=device, dtype=dtype)
        self._intra_packing: tuple[torch.Tensor, torch.Tensor] | None = None
        self._grid_atom_index = (
            torch.arange(len(ligand_atom_types), device=device)
            if self._grid_atoms is None
            else self._grid_atoms
        )
        gridded_lk = lk_ball_grid and self.grids.lk_ball_enabled
        self._lk_heavy_coeffs = (
            self.grids.lk_ball_coeffs if gridded_lk else self.grids.fa_atr_coeffs[:0]
        )
        self._has_grid_waters = bool(
            self._lk_heavy_coeffs.shape[0]
            and self.live_lk_ball.ligand_polar_atoms.numel()
        )

        sfxn = score_function or beta2016_score_function(device=device)

        def weights(score_types):
            return torch.stack([sfxn.get_weight(t) for t in score_types]).to(
                device=device, dtype=dtype
            )

        self._weights = weights(GRID_SCORE_TYPES)
        self._base_weights = self._weights.clone()
        self._hbond_weight = weights((ScoreType.hbond,))[0]
        self._hbond_weight_scalar = float(self._hbond_weight)
        self._lk_ball_weights = weights(LK_BALL_SCORE_TYPES)
        self._lk_ball_weights_114 = self._lk_ball_weights.view(1, 1, 4)

        if (
            lk_ball_grid
            and (self.grids.lk_ball_enabled or self.grids.lk_bridge_enabled)
            and self.grids.lk_ball_weights is None
        ):
            raise ValueError(
                "Rebuild the LK-ball grid: its construction weights are missing"
            )
        if lk_ball_grid and self.grids.lk_ball_weights is not None:
            if not torch.allclose(
                self.grids.lk_ball_weights.to(device=device, dtype=dtype),
                self._lk_ball_weights,
            ):
                raise ValueError(
                    "lk_ball weights must match those used in grid construction"
                )

        self._grid_slot_of = None
        if lk_ball_grid:
            slot_of = torch.full(
                (self.live_lk_ball.n_ligand_atoms,),
                -1,
                dtype=torch.int64,
                device=device,
            )
            slot_of[self._grid_atom_index] = torch.arange(
                self._grid_atom_index.numel(), dtype=torch.int64, device=device
            )
            self._grid_slot_of = slot_of

        self._type_table = self._grid_index[None].clone()
        self._charge_table = self._charges[None].clone()
        self._polar_type_table = None
        self._lk_tables = None
        self._refresh_polar_tables()

        def scales(*values):
            if not self.grids.has_coeff_scales:
                return ()
            return tuple(self._empty_scale if t is None else t for t in values)

        self._atom_scales = scales(
            self.grids.fa_atr_scales,
            self.grids.fa_rep_scales,
            self.grids.fa_sol_scales,
            self.grids.fa_elec_scales,
            self.grids.lk_ball_scales if self._lk_heavy_coeffs.shape[0] else None,
        )
        self._water_scales = scales(
            self.grids.lk_ball_water_scales, self.grids.lk_bridge_scales
        )
        self._can_pack_waters = (
            self.grids.lk_bridge_enabled
            and not self._water_scales
            and self.grid_dtype == torch.float32
            and device.type == "cuda"
            and dtype == torch.float32
        )
        self._device_index = device.index if device.type == "cuda" else None
        self._mps = self._mps_grid_tensors()
        self._water_pair_cache = None

    def _packed_waters(self) -> torch.Tensor | None:
        """Cache an eager FP32 CUDA water/bridge pair on its producing stream."""
        if (
            not self._can_pack_waters
            or torch.compiler.is_compiling()
            or torch.is_inference_mode_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        water, bridge = self.grids.lk_ball_water_coeffs, self.grids.lk_bridge_coeffs
        stream = torch._C._cuda_getCurrentRawStream(self._device_index)
        cache = self._water_pair_cache
        if (
            cache is not None
            and cache[0] == stream
            and cache[2] is water
            and cache[3] is bridge
            and water.data_ptr() == cache[4]
            and water._version == cache[5]
            and water.shape == cache[6]
            and water.stride() == cache[7]
            and bridge.data_ptr() == cache[8]
            and bridge._version == cache[9]
            and bridge.shape == cache[10]
            and bridge.stride() == cache[11]
        ):
            return cache[1]
        if (
            water.numel() * 8 > 256 * 1024**2
            or water.is_inference()
            or bridge.is_inference()
        ):
            return None
        if water.shape != bridge.shape or not (
            water.ndim == 4
            and water.dtype == torch.float32
            and bridge.dtype == torch.float32
            and water.device == self.device
            and bridge.device == self.device
            and water.is_contiguous()
            and bridge.is_contiguous()
        ):
            raise ValueError(
                "water and bridge must be matching contiguous 4D float32 grids on the scoring device"
            )
        packed = torch.stack((water, bridge), dim=-1)
        self._water_pair_cache = (
            stream,
            packed,
            water,
            bridge,
            water.data_ptr(),
            water._version,
            water.shape,
            water.stride(),
            bridge.data_ptr(),
            bridge._version,
            bridge.shape,
            bridge.stride(),
        )
        return packed

    def _refresh_polar_tables(self) -> None:
        """Align polar types and LK-ball water tables with the grid tables' row count."""
        if self._grid_slot_of is None:
            self._has_grid_waters = False
            return
        data = self.live_lk_ball
        rows = self._type_table.shape[0]
        tables = tuple(getattr(data, name) for name in data._water_fields)
        lk_rows = tables[0].shape[0]
        type_table = self._type_table
        if rows == 1 and lk_rows > 1:
            type_table = type_table.expand(lk_rows, -1)
        elif rows % lk_rows:
            raise ValueError("LK-ball tables and grid tables disagree on rows")
        elif rows != lk_rows:
            spread = torch.arange(rows, device=self.device) % lk_rows
            tables = tuple(t[spread] for t in tables)
        polar = tables[0]
        position = self._grid_slot_of[polar.clamp(min=0)]
        real = (polar >= 0) & (position >= 0)
        types = type_table.gather(1, position.clamp(min=0))
        types = torch.where(real, types, types.new_full((), -1))
        if self._polar_type_table is None or self._polar_type_table.shape != (
            types.shape
        ):
            self._polar_type_table = types.contiguous()
            self._lk_tables = tuple(t.clone() for t in tables)
        else:
            self._polar_type_table.copy_(types)
            for buffer, t in zip(self._lk_tables, tables):
                buffer.copy_(t)
        self._has_grid_waters = bool(
            self._lk_heavy_coeffs.shape[0] and self._polar_type_table.numel()
        )

    def _mps_grid_tensors(self) -> dict | None:
        """Metal copies of the per-atom grid kernel's inputs, or None."""
        from tmol.score._mps_offload import mps_offload_enabled

        if (
            self.device.type != "cpu"
            or self._charges.dtype != torch.float32
            or self.grid_dtype in LOW_PRECISION_GRID_DTYPES
            or self.grids.has_coeff_scales
            or not mps_offload_enabled()
        ):
            return None
        mps = torch.device("mps")
        grids = self.grids
        return {
            "grid_atom_index": self._grid_atom_index.to(mps),
            "grid_index": self._type_table.to(mps),
            "charges": self._charge_table.to(mps),
            "atr": grids.fa_atr_coeffs.to(mps),
            "rep": grids.fa_rep_coeffs.to(mps),
            "sol": grids.fa_sol_coeffs.to(mps),
            "elec": grids.fa_elec_coeffs.unsqueeze(0).to(mps),
            "lk": self._lk_heavy_coeffs.to(mps),
            "origin": grids.geometry.origin.to(mps),
            "weights": self._weights.to(mps),
        }

    @property
    def device(self) -> torch.device:
        return self._grid_index.device

    def set_rep_scale(self, scale: float) -> None:
        """Scale the repulsive weight in place, preserving captured CUDA graph addresses."""
        self._weights.copy_(self._base_weights)
        self._weights[_REP_WEIGHT_INDEX] *= scale
        if self._mps is not None:
            self._mps["weights"].copy_(self._weights)
        if self.live_ligand_intra is not None:
            self.live_ligand_intra.set_rep_scale(scale)

    def set_pose_atom_state(
        self,
        grid_index: torch.Tensor | None,
        charges: torch.Tensor | None = None,
        present: torch.Tensor | None = None,
    ) -> None:
        """Give each pose its own ``[pose, atom]`` grid types, charges and mask."""
        if grid_index is None:
            self._set_tables(self._grid_index[None], self._charges[None])
            return
        if charges is None or present is None:
            raise ValueError("per-pose grid state needs charges and a presence mask")
        n_atoms = self._grid_index.shape[0]
        for name, tensor in (
            ("grid index", grid_index),
            ("charges", charges),
            ("presence", present),
        ):
            if tensor.dim() != 2 or tensor.shape[1] != n_atoms:
                raise ValueError(
                    f"per-pose {name} must be [pose, {n_atoms}], got "
                    f"{tuple(tensor.shape)}"
                )
        shape = (grid_index.shape[0], n_atoms)
        grid_index = grid_index.to(device=self.device, dtype=torch.int64)
        charges = charges.to(device=self.device, dtype=self._charges.dtype).expand(
            shape
        )
        present = present.to(device=self.device, dtype=torch.bool).expand(shape)
        self._set_tables(
            torch.where(present, grid_index, grid_index.new_full((), -1)),
            charges,
        )

    def set_intra_topology(
        self,
        block_types: torch.Tensor | None,
        connections: torch.Tensor | None = None,
        packed_index: torch.Tensor | None = None,
        present: torch.Tensor | None = None,
    ) -> None:
        """Set per-pose ligand-intra block types, bonds and slot order, or reset on ``None``."""
        if self.live_ligand_intra is None:
            return
        self.live_ligand_intra.set_pose_topology(block_types, connections)
        if block_types is None or packed_index is None:
            self._intra_packing = None
            return
        if present is None:
            raise ValueError("per-pose intra packing needs a presence mask")
        packed_index = packed_index.to(device=self.device, dtype=torch.int64)
        present = present.to(device=self.device, dtype=torch.bool)
        if (
            self._intra_packing is None
            or self._intra_packing[0].shape != packed_index.shape
        ):
            self._intra_packing = (packed_index.clone(), present.clone())
        else:
            self._intra_packing[0].copy_(packed_index)
            self._intra_packing[1].copy_(present)

    def _set_tables(self, types: torch.Tensor, charges: torch.Tensor) -> None:
        if self._type_table.shape != types.shape:
            self._type_table = types.contiguous().clone()
            self._charge_table = charges.contiguous().clone()
            self._polar_type_table = None
        else:
            self._type_table.copy_(types)
            self._charge_table.copy_(charges)
        self._refresh_polar_tables()
        if self._mps is not None:
            if self._mps["grid_index"].shape != self._type_table.shape:
                self._mps["grid_index"] = self._type_table.to("mps")
                self._mps["charges"] = self._charge_table.to("mps")
            else:
                self._mps["grid_index"].copy_(self._type_table)
                self._mps["charges"].copy_(self._charge_table)

    def _grid_coords(self, coords: torch.Tensor) -> torch.Tensor:
        if self._grid_atoms is None:
            return coords
        return coords.index_select(1, self._grid_atoms)

    def grid_channels(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted ``fa_atr, fa_rep, fa_sol, fa_elec`` per pose, without OOB penalty."""
        with torch.no_grad():
            grid_coords = self._grid_coords(coords.detach())
            n_poses, n_atoms, _ = grid_coords.shape
            grids = self.grids
            indices = grids.geometry.zero_based_index_from_cartesian(
                grid_coords.reshape(-1, 3)
            ).contiguous()
            rows = self._type_table.shape[0]
            if n_poses % rows:
                raise ValueError(
                    "grid tables need one row per pool pose, dividing the batch"
                )
            table_row = torch.arange(n_poses, device=self.device) % rows
            atom_type = self._type_table[table_row].reshape(-1)
            charge = self._charge_table[table_row].reshape(-1)
            keep = atom_type >= 0
            atom_type = atom_type.clamp(min=0)

            def interp(coeffs, scales, grid_idx, penalty_val):
                if scales is not None or coeffs.dtype in LOW_PRECISION_GRID_DTYPES:
                    return interpolate_with_derivatives_scaled(
                        coeffs,
                        self._empty_scale if scales is None else scales,
                        indices,
                        grid_idx,
                        penalty_val,
                    )[0]
                return interpolate_with_derivatives(
                    coeffs, indices, grid_idx, penalty_val
                )[0]

            atr = interp(
                grids.fa_atr_coeffs,
                grids.fa_atr_scales,
                atom_type,
                OUT_OF_BOUNDS_PENALTY,
            )
            rep = interp(grids.fa_rep_coeffs, grids.fa_rep_scales, atom_type, 0.0)
            sol = interp(grids.fa_sol_coeffs, grids.fa_sol_scales, atom_type, 0.0)
            elec = interp(
                grids.fa_elec_coeffs.unsqueeze(0),
                grids.fa_elec_scales,
                torch.zeros_like(atom_type),
                0.0,
            )
            values = torch.stack((atr, ixform_rep(rep), sol, charge * elec), dim=1)
            values = torch.where(keep[:, None], values, values.new_zeros(()))
            return (values.reshape(n_poses, n_atoms, 4) * self._weights).sum(dim=1)

    def value_and_grad(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pose energy ``[pose]`` and gradient ``[pose, atom, 3]``, graph-free."""
        return self._score(coords, need_gradient=True)

    def _score(self, coords: torch.Tensor, *, need_gradient: bool):
        if coords.dtype != self._charges.dtype or coords.device != self.device:
            raise TypeError(
                f"scorer works on {self.device} {self._charges.dtype} coordinates"
            )
        device_guard = (
            torch.cuda.device(coords.device)
            if self._device_index is not None
            and torch._C._cuda_getDevice() != self._device_index
            else _NULLCONTEXT
        )
        with device_guard, torch.no_grad():
            coords = coords.detach().contiguous()
            grids = self.grids
            if self._mps is not None:
                from tmol.score._mps_offload import _commit_mps

                m = self._mps
                pending = grid_score_atoms(
                    coords.to(m["atr"].device),
                    m["grid_atom_index"],
                    m["grid_index"],
                    m["charges"],
                    m["atr"],
                    m["rep"],
                    m["sol"],
                    m["elec"],
                    m["lk"],
                    m["origin"],
                    grids.geometry.voxel_spacing,
                    m["weights"],
                    OUT_OF_BOUNDS_PENALTY,
                )
                _commit_mps()
                live = self._live_terms(coords, need_gradient)
                atom_energies, grad = (t.cpu() for t in pending)
            else:
                if need_gradient:
                    atom_op = (
                        grid_score_atoms_scaled
                        if self._atom_scales
                        else grid_score_atoms
                    )
                    atom_energies, grad = atom_op(
                        coords,
                        self._grid_atom_index,
                        self._type_table,
                        self._charge_table,
                        grids.fa_atr_coeffs,
                        grids.fa_rep_coeffs,
                        grids.fa_sol_coeffs,
                        grids.fa_elec_coeffs.unsqueeze(0),
                        self._lk_heavy_coeffs,
                        *self._atom_scales,
                        grids.geometry.origin,
                        grids.geometry.voxel_spacing,
                        self._weights,
                        OUT_OF_BOUNDS_PENALTY,
                    )
                else:
                    atom_op = (
                        grid_score_atoms_energy_scaled
                        if self._atom_scales
                        else grid_score_atoms_energy
                    )
                    atom_energies = atom_op(
                        coords,
                        self._grid_atom_index,
                        self._type_table,
                        self._charge_table,
                        grids.fa_atr_coeffs,
                        grids.fa_rep_coeffs,
                        grids.fa_sol_coeffs,
                        grids.fa_elec_coeffs.unsqueeze(0),
                        self._lk_heavy_coeffs,
                        *self._atom_scales,
                        grids.geometry.origin,
                        grids.geometry.voxel_spacing,
                        self._weights,
                        OUT_OF_BOUNDS_PENALTY,
                    )
                    grad = None
                live = None
            energies = atom_energies.sum(dim=1)
            if self._has_grid_waters:
                pair = self._packed_waters()
                if need_gradient:
                    waters_op = (
                        grid_score_waters_scaled
                        if self._water_scales
                        else (
                            grid_score_waters
                            if pair is None
                            else grid_score_waters_packed
                        )
                    )
                    energies = waters_op(
                        coords,
                        *self._lk_tables,
                        self._polar_type_table,
                        grids.lk_ball_water_coeffs,
                        grids.lk_bridge_coeffs,
                        *self._water_scales,
                        grids.geometry.origin,
                        grids.geometry.voxel_spacing,
                        GRID_LK_BALL_WATER_DISTANCE,
                        GRID_LK_BALL_FADE,
                        grids.lk_bridge_enabled,
                        energies,
                        grad,
                        *((pair,) if pair is not None else ()),
                    )
                else:
                    waters_op = (
                        grid_score_waters_energy_scaled
                        if self._water_scales
                        else (
                            grid_score_waters_energy
                            if pair is None
                            else grid_score_waters_energy_packed
                        )
                    )
                    energies = waters_op(
                        coords,
                        *self._lk_tables,
                        self._polar_type_table,
                        grids.lk_ball_water_coeffs,
                        grids.lk_bridge_coeffs,
                        *self._water_scales,
                        grids.geometry.origin,
                        grids.geometry.voxel_spacing,
                        GRID_LK_BALL_WATER_DISTANCE,
                        GRID_LK_BALL_FADE,
                        grids.lk_bridge_enabled,
                        energies,
                        *((pair,) if pair is not None else ()),
                    )

            if live is not None:
                for e, g in live:
                    energies.add_(e)
                    if need_gradient:
                        grad.add_(g)
            else:
                self._accumulate_live_terms(coords, energies, grad, need_gradient)
        return energies, grad

    def _intra_term(self, coords: torch.Tensor, need_gradient=True):
        """Ligand-intra energy and gradient, in movable-slot order."""
        data = self.live_ligand_intra
        if self._intra_packing is None:
            return _evaluate_ligand_intra(data, coords, need_gradient=need_gradient)
        packed, safe, present = self._packed_intra_coords(coords)
        energies, gradients = _evaluate_ligand_intra(
            data, packed, need_gradient=need_gradient
        )
        if not need_gradient:
            return energies, None
        spread = gradients.gather(1, safe[..., None].expand(-1, -1, 3))
        return energies, torch.where(
            present[..., None], spread, gradients.new_zeros(())
        )

    def _packed_intra_coords(self, coords: torch.Tensor):
        """Movable coordinates gathered into block-local intra slot order."""
        index, present = self._intra_packing
        n_poses = coords.shape[0]
        if n_poses % index.shape[0]:
            raise ValueError(
                "per-pose intra packing needs one row per pool pose, dividing the batch"
            )
        table_row = torch.arange(n_poses, device=coords.device) % index.shape[0]
        index, present = index[table_row], present[table_row]
        rows = torch.arange(n_poses, device=coords.device)[:, None].expand_as(index)
        safe = torch.where(present, index, index.new_zeros(()))
        packed = coords.new_zeros(coords.shape).index_put_(
            (rows, safe),
            torch.where(present[..., None], coords, coords.new_zeros(())),
            accumulate=True,
        )
        return packed, safe, present

    def block_pair_energies(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted movable block-pair energies, ``[pose, block, block]``."""
        data = self.live_ligand_intra
        if data is None:
            raise ValueError("this scorer has no movable-movable term")
        packed = (
            self._packed_intra_coords(coords)[0]
            if self._intra_packing is not None
            else coords
        )
        with torch.no_grad():
            scorer, _ = _intra_scorer(data, packed.shape[0], block_pairs=True)
            return scorer(packed.contiguous())

    def _weighted_lk_grad(self, g: torch.Tensor) -> torch.Tensor:
        if g.device.type == "cpu":
            flat = g.view(g.shape[0], 4, -1)
            if torch.is_autocast_enabled("cpu"):
                with torch.amp.autocast("cpu", enabled=False):
                    out = torch.matmul(self._lk_ball_weights_114, flat)
            else:
                out = torch.matmul(self._lk_ball_weights_114, flat)
            return out.view(g.shape[0], g.shape[2], 3)
        return (g * self._lk_ball_weights[None, :, None, None]).sum(dim=1)

    def _accumulate_live_terms(
        self,
        coords: torch.Tensor,
        energies: torch.Tensor,
        grad: torch.Tensor | None,
        need_gradient: bool,
    ) -> None:
        if self.live_hbond is not None:
            _validate_ligand_coords(coords, self.live_hbond.n_ligand_atoms, "hbond")
            w = self._hbond_weight_scalar
            if need_gradient:
                e, g = _live_hbond_op(self.live_hbond, coords)
                energies.add_(e, alpha=w)
                grad.add_(g, alpha=w)
            else:
                e = _live_hbond_energy_op(self.live_hbond, coords)
                energies.add_(e, alpha=w)
        if not self.lk_ball_grid and self.live_lk_ball is not None:
            _validate_ligand_coords(coords, self.live_lk_ball.n_ligand_atoms, "LK-ball")
            if need_gradient:
                e, g = _live_lk_ball_op(self.live_lk_ball, coords)
            else:
                e = _live_lk_ball_energy_op(self.live_lk_ball, coords)
                g = None
            if self._device_index is None:
                if torch.is_autocast_enabled("cpu"):
                    with torch.amp.autocast("cpu", enabled=False):
                        energies.addmv_(e, self._lk_ball_weights)
                else:
                    energies.addmv_(e, self._lk_ball_weights)
            else:
                energies.add_((e * self._lk_ball_weights).sum(dim=1))
            if need_gradient:
                grad.add_(self._weighted_lk_grad(g))
        if self.live_ligand_intra is not None:
            e, g = self._intra_term(coords, need_gradient)
            energies.add_(e)
            if need_gradient:
                grad.add_(g)

    def _live_terms(self, coords: torch.Tensor, need_gradient=True) -> list:
        """Weighted (energy, gradient) of each live term, in a fixed order."""
        terms = []
        if self.live_hbond is not None:
            if need_gradient:
                e, g = score_ligand_hbond_with_gradients(self.live_hbond, coords)
                terms.append((self._hbond_weight * e, self._hbond_weight * g))
            else:
                e = score_ligand_hbond(self.live_hbond, coords)
                terms.append((self._hbond_weight * e, None))
        if not self.lk_ball_grid and self.live_lk_ball is not None:
            if need_gradient:
                e, g = score_ligand_lk_ball_with_gradients(self.live_lk_ball, coords)
                terms.append(
                    (
                        (e * self._lk_ball_weights).sum(dim=1),
                        self._weighted_lk_grad(g),
                    )
                )
            else:
                e = score_ligand_lk_ball(self.live_lk_ball, coords)
                terms.append(((e * self._lk_ball_weights).sum(dim=1), None))
        if self.live_ligand_intra is not None:
            terms.append(self._intra_term(coords, need_gradient))
        return terms

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """Per-pose energy, differentiable with respect to ``coords``."""
        if torch.is_grad_enabled() and coords.requires_grad:
            return _AnalyticScore.apply(coords, self.value_and_grad)
        return self._score(coords, need_gradient=False)[0]
