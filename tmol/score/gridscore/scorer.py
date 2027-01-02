"""Scoring of ligand pose batches against a rigid receptor."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Sequence

import torch

from tmol.score import ScoreFunction, _mps_offload, beta2016_score_function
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
    _BASE_GRID_NAMES,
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


def _cpu_precision():
    if torch.is_autocast_enabled("cpu"):
        return torch.amp.autocast("cpu", enabled=False)
    return _NULLCONTEXT


def _copy_or_clone(buf, src, *, clone=True):
    if buf is not None and buf.shape == src.shape:
        return buf.copy_(src)
    return (
        src.clone(memory_format=torch.contiguous_format) if clone else src.contiguous()
    )


class _Interpolation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coeffs, indices, grid_indices):
        args = (coeffs.contiguous(), indices.contiguous(), grid_indices.contiguous())
        vals, d, pens, pd = interpolate_with_derivatives(*args, OUT_OF_BOUNDS_PENALTY)
        ctx.save_for_backward(d, pd)
        return vals, pens

    @staticmethod
    def backward(ctx, grad_values, grad_penalties):
        d, pd = ctx.saved_tensors
        g = torch.zeros_like(d)
        for dv, gv in ((d, grad_values), (pd, grad_penalties)):
            if gv is not None:
                g.add_(dv * gv[:, None])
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
        gdt = self.grid_dtype = g.fa_atr_coeffs.dtype
        f32 = dt == torch.float32
        # Unscaled native kernels contract in coefficient dtype; CPU float32 may request float64 grids.
        self._double_grid = dev.type == "cpu" and f32 and gdt == torch.float64
        if not self._double_grid and gdt not in (*LOW_PRECISION_GRID_DTYPES, dt):
            msg = f"grid_dtype={gdt} must match compute dtype {dt} for unscaled float32/float64 coefficients"
            raise ValueError(msg)
        self._empty_scale = torch.empty(0, dtype=torch.float32, device=dev)
        self.live_hbond = live_hbond and live_hbond.to(dev, dt)
        self.live_lk_ball = live_lk_ball and live_lk_ball.to(dev, dt)
        li = live_ligand_intra
        self.live_ligand_intra = li and li.to(dev, dt, score_function=score_function)
        self.lk_ball_grid = lk_ball_grid
        if lk_ball_grid and self.live_lk_ball is None:
            raise ValueError("gridded LK-ball requires the ligand water topology")
        self._grid_atoms = ga = None if grid_atoms is None else grid_atoms.to(dev)
        to_grid = grids.atom_type_to_grid
        if any(n not in to_grid for n in ligand_atom_types):
            raise ValueError("ligand atom types are absent from the grid")
        gi = [to_grid[n] for n in ligand_atom_types]
        self._grid_index = torch.tensor(gi, dtype=torch.int64, device=dev)
        self._charges = ligand_charges.to(device=dev, dtype=dt)
        self._intra_packing = None
        self._grid_atom_index = (
            torch.arange(len(ligand_atom_types), device=dev) if ga is None else ga
        )
        self._empty_lk_coeffs = g.fa_atr_coeffs.new_empty((0, *g.geometry.dims))
        sfxn = score_function or beta2016_score_function(device=dev)
        self._weights = _score_weights(sfxn, GRID_SCORE_TYPES, dev, dt)
        self._base_weights = self._weights.clone()
        hb_w = _score_weights(sfxn, (ScoreType.hbond,), dev, dt)[0]
        self._hbond_weight, self._hbond_weight_scalar = hb_w, float(hb_w)
        lkw = _score_weights(sfxn, LK_BALL_SCORE_TYPES, dev, dt)
        self._lk_ball_weights, self._lk_ball_weights_114 = lkw, lkw.view(1, 1, 4)
        self._grid_slot_of = None
        if lk_ball_grid:
            gw = g.lk_ball_weights
            if (g.lk_ball_enabled or g.lk_bridge_enabled) and gw is None:
                msg = "Rebuild the LK-ball grid: its construction weights are missing"
                raise ValueError(msg)
            if gw is not None and not torch.allclose(gw.to(dev, dt), lkw):
                msg = "lk_ball weights must match those used in grid construction"
                raise ValueError(msg)
            gai = self._grid_atom_index
            slot = self._grid_index.new_full((self.live_lk_ball.n_ligand_atoms,), -1)
            slot[gai] = torch.arange(gai.numel(), dtype=torch.int64, device=dev)
            self._grid_slot_of = slot
        self._type_table = self._grid_index[None].clone()
        self._charge_table = self._charges[None].clone()
        self._polar_type_table = self._lk_tables = None
        self._refresh_polar_tables()

        def scales(*vals):
            if not g.has_coeff_scales:
                return ()
            return tuple(self._empty_scale if t is None else t for t in vals)

        lk_sc = g.lk_ball_scales if self._lk_heavy_coeffs.shape[0] else None
        base_sc = (getattr(g, f"{n}_scales") for n in _BASE_GRID_NAMES)
        self._atom_scales = scales(*base_sc, lk_sc)
        self._water_scales = scales(g.lk_ball_water_scales, g.lk_bridge_scales)
        f32_g, is_cuda = f32 and gdt == torch.float32, dev.type == "cuda"
        can_w = g.lk_bridge_enabled and not self._water_scales
        self._can_pack_waters = can_w and f32_g and is_cuda
        self._device_index = dev.index if is_cuda else None
        mps_ok = (
            sfxn.offload is not False
            and dev.type == "cpu"
            and f32_g
            and not self._atom_scales
        )
        self._mps = {} if mps_ok and _mps_offload.mps_offload_enabled() else None
        self._water_pair_cache = None

    def _packed_waters(self):
        if not self._can_pack_waters or torch.compiler.is_compiling():
            return None
        if (
            torch.is_inference_mode_enabled()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        w, b = self.grids.lk_ball_water_coeffs, self.grids.lk_bridge_coeffs
        if w.numel() * 8 > 256 * 1024**2 or w.is_inference() or b.is_inference():
            return None
        stream = torch._C._cuda_getCurrentRawStream(self._device_index)
        key = (
            stream,
            *((id(t), t.data_ptr(), t._version, t.shape, t.stride()) for t in (w, b)),
        )
        c = self._water_pair_cache
        if c is not None and c[0] == key and c[2] is w and c[3] is b:
            return c[1]
        ok = w.shape == b.shape and w.ndim == 4 and w.dtype == b.dtype == torch.float32
        dev = self.device
        same = w.is_contiguous() and b.is_contiguous() and w.device == b.device == dev
        if not (ok and same):
            msg = "water and bridge must be matching contiguous 4D float32 grids on the scoring device"
            raise ValueError(msg)
        packed = torch.stack((w, b), dim=-1)
        self._water_pair_cache = (key, packed, w, b)
        return packed

    def _refresh_polar_tables(self):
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
        pt = self._polar_type_table
        self._polar_type_table = _copy_or_clone(pt, types, clone=False)
        prev = self._lk_tables or (None,) * len(tables)
        self._lk_tables = tuple(_copy_or_clone(b, t) for b, t in zip(prev, tables))
        self._has_grid_waters = bool(self._lk_heavy_coeffs.shape[0] and types.numel())

    @property
    def _lk_heavy_coeffs(self) -> torch.Tensor:
        if self.lk_ball_grid and self.grids.lk_ball_enabled:
            return self.grids.lk_ball_coeffs
        return self._empty_lk_coeffs

    def _mps_copy(self, slot: int, src: torch.Tensor) -> torch.Tensor:
        c, ver = self._mps.get(slot), None if src.is_inference() else src._version
        if c is not None and c[0] is src and ver is not None and c[1] == ver:
            return c[2]
        dt = torch.int64 if slot < 2 else torch.float32
        if src.dtype != dt or src.device.type != "cpu":
            raise ValueError(f"grid offload input {slot} must be CPU {dt}")
        with torch.inference_mode(False):
            copy = src.detach().to("mps")
        self._mps[slot] = (src, ver, copy)
        return copy

    def _atom_args(self):
        g = self.grids
        q, orig, w = self._charge_table, g.geometry.origin, self._weights
        if self._double_grid:
            q, orig, w = q.double(), orig.double(), w.double()
        base = [getattr(g, f"{n}_coeffs") for n in _BASE_GRID_NAMES]
        head = (self._grid_atom_index, self._type_table, q, *base)
        ins = (*head, self._lk_heavy_coeffs, orig, w)
        if self._mps is not None:
            # Cache the source, not an ephemeral unsqueezed electrostatics view.
            ins = tuple(self._mps_copy(i, s) for i, s in enumerate(ins))
        *head, elec, lk, orig, w = ins
        tail = (orig, g.geometry.voxel_spacing, w, OUT_OF_BOUNDS_PENALTY)
        return (*head, elec[None], lk, *self._atom_scales, *tail)

    @property
    def device(self) -> torch.device:
        return self._grid_index.device

    def set_rep_scale(self, scale: float) -> None:
        """Scale the repulsive weight in place, preserving captured CUDA graph addresses."""
        self._weights.copy_(self._base_weights)
        self._weights[_REP_WEIGHT_INDEX] *= scale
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
        names = ("grid index", "charges", "presence")
        for name, t in zip(names, (grid_index, charges, present)):
            if t.dim() != 2 or t.shape[1] != na:
                msg = f"per-pose {name} must be [pose, {na}], got {tuple(t.shape)}"
                raise ValueError(msg)
        del t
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
        packed_index = packed_index.to(self.device, torch.int64)
        present = present.to(self.device, torch.bool).expand(packed_index.shape)
        p0, p1 = self._intra_packing or (None, None)
        self._intra_packing = (
            _copy_or_clone(p0, packed_index),
            _copy_or_clone(p1, present),
        )

    def _set_tables(self, types, charges):
        if self._type_table.shape != types.shape:
            self._polar_type_table = self._lk_tables = None
        self._type_table = _copy_or_clone(self._type_table, types)
        self._charge_table = _copy_or_clone(self._charge_table, charges)
        self._refresh_polar_tables()

    def grid_channels(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted ``fa_atr, fa_rep, fa_sol, fa_elec`` per pose, without OOB penalty."""
        with torch.no_grad():
            gc = coords.detach().double() if self._double_grid else coords.detach()
            if self._grid_atoms is not None:
                gc = gc.index_select(1, self._grid_atoms)
            np_, na, _ = gc.shape
            g = self.grids
            zidx = g.geometry.zero_based_index_from_cartesian
            inds = zidx(gc.reshape(-1, 3)).contiguous()
            msg = "grid tables need one row per pool pose, dividing the batch"
            row = _table_row_indices(np_, self._type_table.shape[0], self.device, msg)
            at = self._type_table[row].reshape(-1)
            q = self._charge_table[row].reshape(-1)
            keep, at = at >= 0, at.clamp(min=0)

            def interp(name, grid_idx=at, pen=0.0):
                c, sc = getattr(g, f"{name}_coeffs"), getattr(g, f"{name}_scales")
                c = c[None] if name == "fa_elec" else c
                if sc is not None or c.dtype in LOW_PRECISION_GRID_DTYPES:
                    s = self._empty_scale if sc is None else sc
                    return interpolate_with_derivatives_scaled(
                        c, s, inds, grid_idx, pen
                    )[0]
                return interpolate_with_derivatives(c, inds, grid_idx, pen)[0]

            atr = interp("fa_atr", pen=OUT_OF_BOUNDS_PENALTY)
            rep, sol = interp("fa_rep"), interp("fa_sol")
            elec = interp("fa_elec", torch.zeros_like(at))
            vals = torch.stack((atr, ixform_rep(rep), sol, q * elec), dim=1)
            vals = torch.where(keep[:, None], vals, vals.new_zeros(()))
            channels = (vals.reshape(np_, na, 4) * self._weights).sum(dim=1)
            return channels.to(coords.dtype) if self._double_grid else channels

    def value_and_grad(self, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-pose energy ``[pose]`` and gradient ``[pose, atom, 3]``, graph-free."""
        return self._score(coords, need_gradient=True)

    def _score(self, coords, *, need_gradient):
        if coords.dtype != self._charges.dtype or coords.device != self.device:
            msg = f"scorer works on {self.device} {self._charges.dtype} coordinates"
            raise TypeError(msg)
        di = self._device_index
        switch = di is not None and torch._C._cuda_getDevice() != di
        guard = torch.cuda.device(coords.device) if switch else _NULLCONTEXT
        with guard, torch.no_grad():
            coords, g = coords.detach().contiguous(), self.grids
            orig, sp = g.geometry.origin, g.geometry.voxel_spacing
            args = self._atom_args()
            ops = _SCALED_ATOM_OPS if self._atom_scales else _ATOM_OPS
            grid_coords = coords.double() if self._double_grid else coords
            res = ops[need_gradient](grid_coords.to(args[0].device), *args)
            atom_e, grad = res if need_gradient else (res, None)
            del res, args
            live = None
            if self._mps is not None:
                _mps_offload._commit_mps()
                live = self._accumulate_live_terms(coords, None, None, need_gradient)
                atom_e = atom_e.cpu()
                grad = grad.cpu() if need_gradient else None
            energies = atom_e.sum(dim=1)
            del atom_e
            if self._has_grid_waters:
                ws, pair = self._water_scales, self._packed_waters()
                tail = [t for t in (grad, pair) if t is not None]
                tables = self._lk_tables
                if self._double_grid:
                    tables = [
                        t.double() if t.is_floating_point() else t for t in tables
                    ]
                    orig = orig.double()
                w_in = (grid_coords, *tables, self._polar_type_table)
                w_g = (g.lk_ball_water_coeffs, g.lk_bridge_coeffs, *ws)
                w_c = (orig, sp, GRID_LK_BALL_WATER_DISTANCE, GRID_LK_BALL_FADE)
                ops = _PACKED_WATER_OPS if pair is not None else _WATER_OPS
                ops = _SCALED_WATER_OPS if ws else ops
                energies = ops[need_gradient](
                    *w_in, *w_g, *w_c, g.lk_bridge_enabled, energies, *tail
                )
            if self._double_grid:
                energies = energies.to(coords.dtype)
                grad = grad.to(coords.dtype) if need_gradient else None
            if live is None:
                self._accumulate_live_terms(coords, energies, grad, need_gradient)
            else:
                for e, gr in live:
                    energies.add_(e)
                    if need_gradient:
                        grad.add_(gr)
        return energies, grad

    def _intra_term(self, coords, need_gradient=True):
        data = self.live_ligand_intra
        if self._intra_packing is None:
            return _evaluate_ligand_intra(data, coords, need_gradient=need_gradient)
        packed, safe, pres = self._packed_intra_coords(coords)
        e, g = _evaluate_ligand_intra(data, packed, need_gradient=need_gradient)
        if not need_gradient:
            return e, None
        spread = g.gather(1, safe[..., None].expand(-1, -1, 3))
        return e, torch.where(pres[..., None], spread, g.new_zeros(()))

    def _packed_intra_coords(self, coords):
        idx, pres = self._intra_packing
        np_, dev = coords.shape[0], coords.device
        msg = "per-pose intra packing needs one row per pool pose, dividing the batch"
        row = _table_row_indices(np_, idx.shape[0], dev, msg)
        idx, pres = idx[row], pres[row]
        rows = torch.arange(np_, device=dev)[:, None].expand_as(idx)
        safe = torch.where(pres, idx, idx.new_zeros(()))
        vals = torch.where(pres[..., None], coords, coords.new_zeros(()))
        out = coords.new_zeros(coords.shape)
        packed = out.index_put_((rows, safe), vals, accumulate=True)
        return packed, safe, pres

    def block_pair_energies(self, coords: torch.Tensor) -> torch.Tensor:
        """Weighted movable block-pair energies, ``[pose, block, block]``."""
        if (live_intra := self.live_ligand_intra) is None:
            raise ValueError("this scorer has no movable-movable term")
        if self._intra_packing is not None:
            coords = self._packed_intra_coords(coords)[0]
        with torch.no_grad():
            fn, _ = _intra_scorer(live_intra, coords.shape[0], block_pairs=True)
            return fn(coords.contiguous())

    def _weighted_lk_grad(self, g):
        if g.device.type == "cpu":
            with _cpu_precision():
                out = torch.matmul(self._lk_ball_weights_114, g.view(g.shape[0], 4, -1))
            return out.view(g.shape[0], g.shape[2], 3)
        return (g * self._lk_ball_weights[None, :, None, None]).sum(dim=1)

    def _accumulate_live_terms(self, coords, energies, grad, need_gradient):
        deferred = [] if energies is None else None

        def emit(e, g, alpha=1, w=None):
            if energies is None:
                if w is not None:
                    e, g = w * e, (w * g if need_gradient else g)
                deferred.append((e, g))
            else:
                energies.add_(e, alpha=alpha)
                if need_gradient:
                    grad.add_(g, alpha=alpha)

        def run_live(op, eop, data, label):
            _validate_ligand_coords(coords, data.n_ligand_atoms, label)
            return op(data, coords) if need_gradient else (eop(data, coords), None)

        if (hb := self.live_hbond) is not None:
            e, g = run_live(_live_hbond_op, _live_hbond_energy_op, hb, "hbond")
            emit(e, g, self._hbond_weight_scalar, self._hbond_weight)
        if not self.lk_ball_grid and (lk := self.live_lk_ball) is not None:
            e, g = run_live(_live_lk_ball_op, _live_lk_ball_energy_op, lk, "LK-ball")
            wg = self._weighted_lk_grad(g) if need_gradient else None
            del g
            if energies is not None and self._device_index is None:
                with _cpu_precision():
                    energies.addmv_(e, self._lk_ball_weights)
                if need_gradient:
                    grad.add_(wg)
            else:
                emit((e * self._lk_ball_weights).sum(dim=1), wg)
            del e, wg
        if self.live_ligand_intra is not None:
            emit(*self._intra_term(coords, need_gradient))
        return deferred

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """Per-pose energy, differentiable with respect to ``coords``."""
        if torch.is_grad_enabled() and coords.requires_grad:
            return _AnalyticScore.apply(coords, self.value_and_grad)
        return self._score(coords, need_gradient=False)[0]
