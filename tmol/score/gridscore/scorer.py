"""Scoring of ligand pose batches against a rigid receptor."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import torch

from tmol.score import ScoreFunction, beta2016_score_function
from tmol.score._score_types import ScoreType

from ._common import (
    _AnalyticScore,
    _table_row_indices,
    validate_ligand_coords as _validate_ligand_coords,
)
from .grid import (
    GRID_LK_BALL_FADE,
    GRID_LK_BALL_WATER_DISTANCE,
    GRID_SCORE_TYPES,
    LK_BALL_SCORE_TYPES,
    LOW_PRECISION_GRID_DTYPES,
    OUT_OF_BOUNDS_PENALTY,
    GridSet,
    _score_weights,
    ixform_rep,
)
from .live_hbond import LiveHBondData, _live_hbond_energy_op, _live_hbond_op
from .live_ligand_intra import (
    LiveLigandIntraData,
    _evaluate_ligand_intra,
    _intra_scorer,
)
from .live_lk_ball import LiveLKBallData, _live_lk_ball_energy_op, _live_lk_ball_op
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
_ATOM_OPS = (grid_score_atoms_energy, grid_score_atoms)
_SCALED_ATOM_OPS = (grid_score_atoms_energy_scaled, grid_score_atoms_scaled)
_WATER_OPS = (grid_score_waters_energy, grid_score_waters)
_SCALED_WATER_OPS = (grid_score_waters_energy_scaled, grid_score_waters_scaled)
_PACKED_WATER_OPS = (grid_score_waters_energy_packed, grid_score_waters_packed)
_MPS_ATOM_KEYS = tuple(
    "grid_atom_index grid_index charges atr rep sol elec lk origin".split()
)


def _cpu_precision():
    if torch.is_autocast_enabled("cpu"):
        return torch.amp.autocast("cpu", enabled=False)
    return _NULLCONTEXT


def _grid_layout(t):
    return t.data_ptr(), t._version, t.shape, t.stride()


def _copy_or_clone(
    buf: torch.Tensor | None,
    src: torch.Tensor,
    device: torch.device | str | None = None,
    *,
    clone: bool = True,
) -> torch.Tensor:
    if buf is not None and buf.shape == src.shape:
        buf.copy_(src)
        return buf
    if device is not None:
        return src.to(device)
    if clone:
        return src.clone(memory_format=torch.contiguous_format)
    return src.contiguous()


class _Interpolation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coeffs, indices, grid_indices):
        args = (coeffs.contiguous(), indices.contiguous(), grid_indices.contiguous())
        vals, derivs, pens, pderivs = interpolate_with_derivatives(
            *args, OUT_OF_BOUNDS_PENALTY
        )
        ctx.save_for_backward(derivs, pderivs)
        return vals, pens

    @staticmethod
    def backward(ctx, grad_values, grad_penalties):
        derivs, pderivs = ctx.saved_tensors
        g = torch.zeros_like(derivs)
        for d, gv in ((derivs, grad_values), (pderivs, grad_penalties)):
            if gv is not None:
                g.add_(d * gv[:, None])
        return None, g, None


def interpolate_grid(
    coefficients: torch.Tensor,
    indices: torch.Tensor,
    grid_indices: torch.Tensor,
    penalty: bool = False,
):
    """Boundary-clamped tricubic B-spline values at zero-based ``indices``."""
    vals, pens = _Interpolation.apply(coefficients, indices, grid_indices)
    return (vals, pens) if penalty else vals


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
        dev = torch.empty(0, device=device).device
        dt = torch.get_default_dtype() if dtype is None else dtype
        g = self.grids = grids.on(device=dev, dtype=dt, grid_dtype=grid_dtype)
        self.grid_dtype = g.fa_atr_coeffs.dtype
        self._empty_scale = torch.empty(0, dtype=torch.float32, device=dev)
        self.live_hbond = live_hbond and live_hbond.to(dev, dt)
        self.live_lk_ball = live_lk_ball and live_lk_ball.to(dev, dt)
        self.live_ligand_intra = live_ligand_intra and live_ligand_intra.to(
            dev, dt, score_function=score_function
        )
        self.lk_ball_grid = lk_ball_grid
        if lk_ball_grid and self.live_lk_ball is None:
            raise ValueError("gridded LK-ball requires the ligand water topology")
        self._grid_atoms = None if grid_atoms is None else grid_atoms.to(dev)

        to_grid = grids.atom_type_to_grid
        if any(n not in to_grid for n in ligand_atom_types):
            raise ValueError("ligand atom types are absent from the grid")
        idx = [to_grid[n] for n in ligand_atom_types]
        self._grid_index = torch.tensor(idx, dtype=torch.int64, device=dev)
        self._charges = ligand_charges.to(device=dev, dtype=dt)
        self._intra_packing: tuple[torch.Tensor, torch.Tensor] | None = None
        ga = self._grid_atoms
        self._grid_atom_index = (
            torch.arange(len(ligand_atom_types), device=dev) if ga is None else ga
        )
        self._lk_heavy_coeffs = (
            g.lk_ball_coeffs
            if lk_ball_grid and g.lk_ball_enabled
            else g.fa_atr_coeffs[:0]
        )

        sfxn = score_function or beta2016_score_function(device=dev)
        self._weights = _score_weights(sfxn, GRID_SCORE_TYPES, dev, dt)
        self._base_weights = self._weights.clone()
        self._hbond_weight = _score_weights(sfxn, (ScoreType.hbond,), dev, dt)[0]
        self._hbond_weight_scalar = float(self._hbond_weight)
        self._lk_ball_weights = _score_weights(sfxn, LK_BALL_SCORE_TYPES, dev, dt)
        self._lk_ball_weights_114 = self._lk_ball_weights.view(1, 1, 4)

        self._grid_slot_of = None
        if lk_ball_grid:
            g_w = g.lk_ball_weights
            if (g.lk_ball_enabled or g.lk_bridge_enabled) and g_w is None:
                raise ValueError(
                    "Rebuild the LK-ball grid: its construction weights are missing"
                )
            if g_w is not None and not torch.allclose(
                g_w.to(device=dev, dtype=dt), self._lk_ball_weights
            ):
                raise ValueError(
                    "lk_ball weights must match those used in grid construction"
                )
            n_lig = self.live_lk_ball.n_ligand_atoms
            slot_of = torch.full((n_lig,), -1, dtype=torch.int64, device=dev)
            gi = self._grid_atom_index
            slot_of[gi] = torch.arange(gi.numel(), dtype=torch.int64, device=dev)
            self._grid_slot_of = slot_of

        self._type_table = self._grid_index[None].clone()
        self._charge_table = self._charges[None].clone()
        self._polar_type_table = self._lk_tables = None
        self._refresh_polar_tables()

        def scales(*vals):
            if not g.has_coeff_scales:
                return ()
            return tuple(self._empty_scale if t is None else t for t in vals)

        lk_sc = g.lk_ball_scales if self._lk_heavy_coeffs.shape[0] else None
        self._atom_scales = scales(
            g.fa_atr_scales, g.fa_rep_scales, g.fa_sol_scales, g.fa_elec_scales, lk_sc
        )
        self._water_scales = scales(g.lk_ball_water_scales, g.lk_bridge_scales)
        self._can_pack_waters = (
            g.lk_bridge_enabled
            and not self._water_scales
            and self.grid_dtype == dt == torch.float32
            and dev.type == "cuda"
        )
        self._device_index = dev.index if dev.type == "cuda" else None
        self._mps, self._water_pair_cache = self._mps_grid_tensors(), None

    def _packed_waters(self) -> torch.Tensor | None:
        if (
            not self._can_pack_waters
            or torch.compiler.is_compiling()
            or torch.is_inference_mode_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        w, b = self.grids.lk_ball_water_coeffs, self.grids.lk_bridge_coeffs
        if w.numel() * 8 > 256 * 1024**2 or w.is_inference() or b.is_inference():
            return None
        stream = torch._C._cuda_getCurrentRawStream(self._device_index)
        key = (stream, id(w), id(b), _grid_layout(w), _grid_layout(b))
        c = self._water_pair_cache
        if c is not None and c[0] == key and c[2] is w and c[3] is b:
            return c[1]
        if not (
            w.shape == b.shape
            and w.ndim == 4
            and w.dtype == b.dtype == torch.float32
            and w.device == b.device == self.device
            and w.is_contiguous()
            and b.is_contiguous()
        ):
            raise ValueError(
                "water and bridge must be matching contiguous 4D float32 grids on the scoring device"
            )
        packed = torch.stack((w, b), dim=-1)
        self._water_pair_cache = (key, packed, w, b)
        return packed

    def _refresh_polar_tables(self) -> None:
        if self._grid_slot_of is None:
            self._has_grid_waters = False
            return
        data, rows = self.live_lk_ball, self._type_table.shape[0]
        tables = tuple(getattr(data, n) for n in data._water_fields)
        lk_rows, tt = tables[0].shape[0], self._type_table
        if rows == 1 and lk_rows > 1:
            tt = tt.expand(lk_rows, -1)
        elif rows % lk_rows:
            raise ValueError("LK-ball tables and grid tables disagree on rows")
        elif rows != lk_rows:
            sp = torch.arange(rows, device=self.device) % lk_rows
            tables = tuple(t[sp] for t in tables)
        pol = tables[0]
        pos = self._grid_slot_of[pol.clamp(min=0)]
        valid = (pol >= 0) & (pos >= 0)
        types = torch.where(valid, tt.gather(1, pos.clamp(min=0)), tt.new_full((), -1))
        self._polar_type_table = _copy_or_clone(
            self._polar_type_table, types, clone=False
        )
        prev = self._lk_tables or (None,) * len(tables)
        self._lk_tables = tuple(_copy_or_clone(b, t) for b, t in zip(prev, tables))
        self._has_grid_waters = bool(
            self._lk_heavy_coeffs.shape[0] and self._polar_type_table.numel()
        )

    def _atom_coeffs(self):
        g = self.grids
        base = (g.fa_atr_coeffs, g.fa_rep_coeffs, g.fa_sol_coeffs)
        return (*base, g.fa_elec_coeffs.unsqueeze(0), self._lk_heavy_coeffs)

    def _mps_grid_tensors(self) -> dict | None:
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
        head = (self._grid_atom_index, self._type_table, self._charge_table)
        tail = (*self._atom_coeffs(), self.grids.geometry.origin, self._weights)
        keys = (*_MPS_ATOM_KEYS, "weights")
        return {k: v.to(mps) for k, v in zip(keys, (*head, *tail))}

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
        na = self._grid_index.shape[0]
        items = (
            ("grid index", grid_index),
            ("charges", charges),
            ("presence", present),
        )
        for name, t in items:
            if t.dim() != 2 or t.shape[1] != na:
                raise ValueError(
                    f"per-pose {name} must be [pose, {na}], got {tuple(t.shape)}"
                )
        del items, t
        sh = (grid_index.shape[0], na)
        grid_index = grid_index.to(device=self.device, dtype=torch.int64)
        charges = charges.to(device=self.device, dtype=self._charges.dtype).expand(sh)
        present = present.to(device=self.device, dtype=torch.bool).expand(sh)
        grid_index = torch.where(present, grid_index, grid_index.new_full((), -1))
        del present
        self._set_tables(grid_index, charges)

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
        present = present.to(device=self.device, dtype=torch.bool).expand(
            packed_index.shape
        )
        prev = self._intra_packing or (None, None)
        self._intra_packing = (
            _copy_or_clone(prev[0], packed_index),
            _copy_or_clone(prev[1], present),
        )

    def _set_tables(self, types: torch.Tensor, charges: torch.Tensor) -> None:
        if self._type_table.shape != types.shape:
            self._polar_type_table = self._lk_tables = None
        self._type_table = _copy_or_clone(self._type_table, types)
        self._charge_table = _copy_or_clone(self._charge_table, charges)
        self._refresh_polar_tables()
        if (m := self._mps) is not None:
            m["grid_index"] = _copy_or_clone(m["grid_index"], self._type_table, "mps")
            m["charges"] = _copy_or_clone(m["charges"], self._charge_table, "mps")

    def _grid_coords(self, coords: torch.Tensor) -> torch.Tensor:
        ga = self._grid_atoms
        return coords if ga is None else coords.index_select(1, ga)

    def grid_channels(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted ``fa_atr, fa_rep, fa_sol, fa_elec`` per pose, without OOB penalty."""
        with torch.no_grad():
            gc = self._grid_coords(coords.detach())
            np_, na, _ = gc.shape
            g = self.grids
            raw_inds = g.geometry.zero_based_index_from_cartesian(gc.reshape(-1, 3))
            inds = raw_inds.contiguous()
            msg = "grid tables need one row per pool pose, dividing the batch"
            row = _table_row_indices(np_, self._type_table.shape[0], self.device, msg)
            at = self._type_table[row].reshape(-1)
            q = self._charge_table[row].reshape(-1)
            keep, at = at >= 0, at.clamp(min=0)

            def interp(coeffs, scales, grid_idx=at, pen=0.0):
                if scales is not None or coeffs.dtype in LOW_PRECISION_GRID_DTYPES:
                    sc = self._empty_scale if scales is None else scales
                    fn = interpolate_with_derivatives_scaled
                    return fn(coeffs, sc, inds, grid_idx, pen)[0]
                return interpolate_with_derivatives(coeffs, inds, grid_idx, pen)[0]

            atr = interp(g.fa_atr_coeffs, g.fa_atr_scales, pen=OUT_OF_BOUNDS_PENALTY)
            rep = interp(g.fa_rep_coeffs, g.fa_rep_scales)
            sol = interp(g.fa_sol_coeffs, g.fa_sol_scales)
            elec = interp(
                g.fa_elec_coeffs.unsqueeze(0), g.fa_elec_scales, torch.zeros_like(at)
            )
            vals = torch.stack((atr, ixform_rep(rep), sol, q * elec), dim=1)
            vals = torch.where(keep[:, None], vals, vals.new_zeros(()))
            return (vals.reshape(np_, na, 4) * self._weights).sum(dim=1)

    def value_and_grad(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pose energy ``[pose]`` and gradient ``[pose, atom, 3]``, graph-free."""
        return self._score(coords, need_gradient=True)

    def _score(self, coords: torch.Tensor, *, need_gradient: bool):
        if coords.dtype != self._charges.dtype or coords.device != self.device:
            raise TypeError(
                f"scorer works on {self.device} {self._charges.dtype} coordinates"
            )
        switch = (
            self._device_index is not None
            and torch._C._cuda_getDevice() != self._device_index
        )
        guard = torch.cuda.device(coords.device) if switch else _NULLCONTEXT
        with guard, torch.no_grad():
            coords, g = coords.detach().contiguous(), self.grids
            orig, sp = g.geometry.origin, g.geometry.voxel_spacing
            if (m := self._mps) is not None:
                from tmol.score._mps_offload import _commit_mps

                mvals = [m[k] for k in _MPS_ATOM_KEYS]
                pending = grid_score_atoms(
                    coords.to(m["atr"].device),
                    *mvals,
                    sp,
                    m["weights"],
                    OUT_OF_BOUNDS_PENALTY,
                )
                _commit_mps()
                live = self._accumulate_live_terms(coords, None, None, need_gradient)
                atom_e, grad = (t.cpu() for t in pending)
                del pending
            else:
                ops = _SCALED_ATOM_OPS if self._atom_scales else _ATOM_OPS
                tabs = (self._grid_atom_index, self._type_table, self._charge_table)
                cfg = (*self._atom_coeffs(), *self._atom_scales, orig, sp)
                res = ops[need_gradient](
                    coords, *tabs, *cfg, self._weights, OUT_OF_BOUNDS_PENALTY
                )
                atom_e, grad = res if need_gradient else (res, None)
                del res, tabs, cfg
                live = None
            energies = atom_e.sum(dim=1)
            del atom_e
            if self._has_grid_waters:
                pair = self._packed_waters()
                wops = (
                    _SCALED_WATER_OPS
                    if self._water_scales
                    else (_WATER_OPS if pair is None else _PACKED_WATER_OPS)
                )
                tail = [
                    t for t in (grad if need_gradient else None, pair) if t is not None
                ]
                w_in = (coords, *self._lk_tables, self._polar_type_table)
                w_g = (g.lk_ball_water_coeffs, g.lk_bridge_coeffs, *self._water_scales)
                w_c = (orig, sp, GRID_LK_BALL_WATER_DISTANCE, GRID_LK_BALL_FADE)
                energies = wops[need_gradient](
                    *w_in, *w_g, *w_c, g.lk_bridge_enabled, energies, *tail
                )
            if live is not None:
                for e, gr in live:
                    energies.add_(e)
                    if need_gradient:
                        grad.add_(gr)
            else:
                self._accumulate_live_terms(coords, energies, grad, need_gradient)
        return energies, grad

    def _intra_term(self, coords: torch.Tensor, need_gradient=True):
        data = self.live_ligand_intra
        if self._intra_packing is None:
            return _evaluate_ligand_intra(data, coords, need_gradient=need_gradient)
        packed, safe, pres = self._packed_intra_coords(coords)
        e, g = _evaluate_ligand_intra(data, packed, need_gradient=need_gradient)
        if not need_gradient:
            return e, None
        spread = g.gather(1, safe[..., None].expand(-1, -1, 3))
        return e, torch.where(pres[..., None], spread, g.new_zeros(()))

    def _packed_intra_coords(self, coords: torch.Tensor):
        idx, pres = self._intra_packing
        np_ = coords.shape[0]
        msg = "per-pose intra packing needs one row per pool pose, dividing the batch"
        row = _table_row_indices(np_, idx.shape[0], coords.device, msg)
        idx, pres = idx[row], pres[row]
        rows = torch.arange(np_, device=coords.device)[:, None].expand_as(idx)
        safe = torch.where(pres, idx, idx.new_zeros(()))
        packed = coords.new_zeros(coords.shape)
        vals = torch.where(pres[..., None], coords, coords.new_zeros(()))
        packed = packed.index_put_((rows, safe), vals, accumulate=True)
        return packed, safe, pres

    def block_pair_energies(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted movable block-pair energies, ``[pose, block, block]``."""
        if (live_intra := self.live_ligand_intra) is None:
            raise ValueError("this scorer has no movable-movable term")
        p = coords
        if self._intra_packing is not None:
            p = self._packed_intra_coords(coords)[0]
        with torch.no_grad():
            fn = _intra_scorer(live_intra, p.shape[0], block_pairs=True)[0]
            return fn(p.contiguous())

    def _weighted_lk_grad(self, g: torch.Tensor) -> torch.Tensor:
        if g.device.type == "cpu":
            with _cpu_precision():
                out = torch.matmul(self._lk_ball_weights_114, g.view(g.shape[0], 4, -1))
            return out.view(g.shape[0], g.shape[2], 3)
        return (g * self._lk_ball_weights[None, :, None, None]).sum(dim=1)

    def _accumulate_live_terms(
        self,
        coords: torch.Tensor,
        energies: torch.Tensor | None,
        grad: torch.Tensor | None,
        need_gradient: bool,
    ):
        deferred = [] if energies is None else None

        def emit(e, g, alpha=None):
            if energies is None:
                deferred.append((e, g))
            else:
                kw = {} if alpha is None else {"alpha": alpha}
                energies.add_(e, **kw)
                if need_gradient:
                    grad.add_(g, **kw)

        def run_live(op, eop, data, label):
            _validate_ligand_coords(coords, data.n_ligand_atoms, label)
            return op(data, coords) if need_gradient else (eop(data, coords), None)

        if (hb := self.live_hbond) is not None:
            e, g = run_live(_live_hbond_op, _live_hbond_energy_op, hb, "hbond")
            if energies is not None:
                emit(e, g, self._hbond_weight_scalar)
            else:
                w = self._hbond_weight
                emit(w * e, w * g if need_gradient else None)
            del e, g
        if not self.lk_ball_grid and (lk := self.live_lk_ball) is not None:
            e, g = run_live(_live_lk_ball_op, _live_lk_ball_energy_op, lk, "LK-ball")
            if energies is not None:
                if self._device_index is None:
                    with _cpu_precision():
                        energies.addmv_(e, self._lk_ball_weights)
                else:
                    energies.add_((e * self._lk_ball_weights).sum(dim=1))
                if need_gradient:
                    grad.add_(self._weighted_lk_grad(g))
            else:
                deferred.append(
                    (
                        (e * self._lk_ball_weights).sum(dim=1),
                        self._weighted_lk_grad(g) if need_gradient else None,
                    )
                )
            del e, g
        if self.live_ligand_intra is not None:
            emit(*self._intra_term(coords, need_gradient))
        return deferred

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """Per-pose energy, differentiable with respect to ``coords``."""
        if torch.is_grad_enabled() and coords.requires_grad:
            return _AnalyticScore.apply(coords, self.value_and_grad)
        return self._score(coords, need_gradient=False)[0]
