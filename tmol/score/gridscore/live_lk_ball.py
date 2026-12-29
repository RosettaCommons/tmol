"""Live ligand--receptor LK-ball terms for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from tmol._load_ext import _load_bridge
from tmol.database import ParameterDatabase
from tmol.score._standard_terms import (
    LKBallEnergyTerm,
    _water_inputs,
    _water_torsions,
)
from tmol.score.common._scoring_module import _float64_parameters
from tmol.utility._device import _numpy_from_tensors
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.lk_ball import LK_BALL_TYPE_FIELDS, lk_ball_type_columns
from tmol_core.scoring.plan import pose_score_inputs

from ._common import (
    LiveData,
    _SharedReceptorTerms,
    _get_shared,
    _live_energy_with_gradients,
    _live_operator,
    _prepared_term,
    _receptor_cells,
    derived_atom_indices,
    live_energy,
    pad_variant_tables,
)
from ._movable import ligand_variants, live_query_atoms, pose_atom_table
from .potentials.compiled import (
    live_lk_ball as _live_lk_ball_kernel,
    live_lk_ball_energy as _live_lk_ball_energy_kernel,
)

MAX_N_WATER = 4
_WATER_FIELDS = (
    "ligand_polar_atoms",
    "ligand_water_kinds",
    "ligand_water_atoms",
    "ligand_water_params",
    "ligand_water_is_ring",
)
_LK_BALL_FIELDS = (
    "ligand_atom_params",
    "ligand_heavy_atoms",
    "ligand_polar_atoms",
    "ligand_atom_to_polar",
    *_WATER_FIELDS[1:],
    "receptor_coords",
    "receptor_params",
    "receptor_waters",
    "cell_origin",
    "cell_dims",
    "receptor_cell_offsets",
    "receptor_cell_indices",
    "receptor_polar_cell_offsets",
    "receptor_polar_cell_indices",
    "global_params",
)


@dataclass(frozen=True)
class LiveLKBallData(LiveData):
    """One shared rigid-receptor LK-ball structure and ligand topology."""

    _water_fields = _WATER_FIELDS
    _variant_fields = (
        *_WATER_FIELDS,
        "ligand_atom_params",
        "ligand_heavy_atoms",
        "ligand_atom_to_polar",
    )

    n_ligand_atoms: int
    ligand_atom_params: torch.Tensor
    ligand_heavy_atoms: torch.Tensor
    ligand_polar_atoms: torch.Tensor
    ligand_atom_to_polar: torch.Tensor
    ligand_water_kinds: torch.Tensor
    ligand_water_atoms: torch.Tensor
    ligand_water_params: torch.Tensor
    ligand_water_is_ring: torch.Tensor
    receptor_coords: torch.Tensor
    receptor_params: torch.Tensor
    receptor_waters: torch.Tensor
    receptor_polar_atoms: torch.Tensor
    cell_origin: torch.Tensor
    cell_dims: torch.Tensor
    receptor_cell_offsets: torch.Tensor
    receptor_cell_indices: torch.Tensor
    receptor_polar_cell_offsets: torch.Tensor
    receptor_polar_cell_indices: torch.Tensor
    global_params: torch.Tensor
    variant_waters: dict = field(default_factory=dict, compare=False, repr=False)

    def _set_pose_tables(self, tables, slot_of):
        if slot_of is not None:
            polar = tables[0].to(slot_of.device)
            if bool(((polar >= 0) & (slot_of[polar.clamp(min=0)] < 0)).any()):
                raise ValueError("an LK-ball polar atom is not grid-scored")
        self._set_variant_tables(tables)

    def _rebuild_cell_lists(self, values: dict[str, Any]) -> None:
        cutoff = float(values["global_params"][0, 4])
        values.update(
            _lk_ball_cells(
                values["receptor_coords"], values["receptor_polar_atoms"], cutoff
            )
        )


def _lk_ball_cells(rec_c: torch.Tensor, rec_polar: torch.Tensor, cutoff: float):
    return _receptor_cells(
        rec_c,
        cutoff,
        label="receptor LK-ball atom",
        receptor=(rec_c, None),
        receptor_polar=(rec_c[rec_polar], rec_polar),
    )


def _pack_type_params(term: LKBallEnergyTerm) -> torch.Tensor:
    p = term.ljlk_param_resolver.type_params
    fields = {k: getattr(p, k).to(dtype=torch.float64) for k in LK_BALL_TYPE_FIELDS}
    return torch.stack(lk_ball_type_columns(fields), dim=1).contiguous()


def _generate_reference_waters(
    pose_stack: PoseStack,
    term: LKBallEnergyTerm,
    *,
    water_distance: float | None = None,
) -> torch.Tensor:
    pbt = pose_stack.packed_block_types
    wg = term._lk_ball_water_gen_global_params
    if water_distance is not None:
        wg = wg.to(torch.float64).clone()
        wg[:, 0] = water_distance
    coords = pose_stack.coords.reshape(-1, 3).double().contiguous()
    params = _float64_parameters(
        term._water_parameters(pose_stack, pbt.hbpbt_params, wg)
    )
    inputs = _water_inputs((coords, *pose_score_inputs(pose_stack)), params, False)
    with torch.no_grad():
        return _load_bridge().water_gen(coords, inputs)


def _rescale_reference_waters(
    pose_stack: PoseStack,
    reference_waters: torch.Tensor,
    term: LKBallEnergyTerm,
    water_distance: float,
) -> torch.Tensor:
    scale = water_distance / float(term._lk_ball_water_gen_global_params[0, 0])
    c = pose_stack.coords.reshape(-1, 3).to(
        device=reference_waters.device, dtype=torch.float64
    )
    return c[:, None, :] + scale * (reference_waters - c[:, None, :])


def _ligand_water_topology(
    pose_stack: PoseStack,
    ligand_block: int,
    term: LKBallEnergyTerm,
    derived_atom_inds: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    bt = pose_stack.block_type(0, ligand_block)
    hb, n = bt.hbbt_params, bt.n_atoms
    off = int(pose_stack.block_coord_offset64[0, ligand_block])
    end = off + n
    polar = np.union1d(hb.don_hvy_inds, hb.acc_inds).astype(np.int64, copy=False)
    a2p = np.full(n, -1, dtype=np.int64)
    a2p[polar] = np.arange(polar.size)
    kinds = np.zeros((polar.size, MAX_N_WATER), dtype=np.int64)
    atoms = np.full((*kinds.shape, 3), -1, dtype=np.int64)
    params = np.zeros(atoms.shape, dtype=np.float64)
    rings = np.zeros_like(kinds)

    wg, bases, *torsions = _numpy_from_tensors(
        term._lk_ball_water_gen_global_params[0],
        derived_atom_inds[off:end, 1:3],
        *_water_torsions(term.ljlk_param_resolver.global_params),
    )
    wdist = float(wg[0])

    def claim(site_idx, slot, who):
        if not 0 <= slot < MAX_N_WATER:
            raise RuntimeError(f"ligand {who} water slot exceeds MAX_N_WATER")
        if site_idx < 0 or int(kinds[site_idx, slot]) != 0:
            raise RuntimeError(f"ligand {who} water topology is inconsistent")

    for tile in range(hb.tile_n_donH.shape[0]):
        for s in range(int(hb.tile_n_donH[tile])):
            h = tile * term.tile_size + int(hb.tile_donH_inds[tile, s])
            d = int(hb.tile_donH_hvy_inds[tile, s])
            slot = int(hb.tile_which_donH_of_donH_hvy[tile, s])
            if not (0 <= d < n and 0 <= h < n):
                raise RuntimeError("ligand donor water geometry is not block-local")
            pi = int(a2p[d])
            claim(pi, slot, "donor")
            kinds[pi, slot] = 1
            atoms[pi, slot, :2] = (d, h)
            params[pi, slot, 0] = wdist

    accs = {
        tile * term.tile_size
        + int(hb.tile_acc_inds[tile, s]): (
            int(hb.tile_acceptor_hybridization[tile, s]),
            int(hb.tile_acceptor_n_attached_H[tile, s]),
        )
        for tile in range(hb.tile_n_acc.shape[0])
        for s in range(int(hb.tile_n_acc[tile]))
    }
    for acc in map(int, hb.acc_inds.tolist()):
        hyb, woff = accs[acc]
        b, b0 = bases[acc]
        if b < 0 or b0 < 0 or b == b0:
            continue
        if not (off <= b < end and off <= b0 < end):
            raise ValueError(
                "ligand acceptor water geometry crosses a block boundary; "
                "live grid LK-ball cannot represent it"
            )
        if not 1 <= hyb <= len(torsions):
            raise RuntimeError("ligand acceptor has unsupported hybridization")
        pi = int(a2p[acc])
        for wi, tor in enumerate(torsions[hyb - 1]):
            slot = woff + wi
            claim(pi, slot, "acceptor")
            kinds[pi, slot] = 2
            atoms[pi, slot] = (acc, b - off, b0 - off)
            params[pi, slot] = (wdist, wg[hyb], tor)
            rings[pi, slot] = int(hyb == 3)

    dev = pose_stack.device
    return tuple(
        torch.from_numpy(t).to(dev, non_blocking=dev.type == "cuda")
        for t in (polar, a2p, kinds, atoms, params, rings)
    )


def ligand_variant_waters(
    pose_stack: PoseStack,
    ligand_block: int,
    term: LKBallEnergyTerm,
    atom_maps: dict,
) -> dict:
    """Each bound form's ligand polar sites and waters, in movable slots."""
    tables = {}
    for idx, var, inv in ligand_variants(pose_stack, ligand_block, atom_maps):
        polar, _, kinds, atoms, params, rings = _ligand_water_topology(
            var, 0, term, derived_atom_indices(var)
        )
        tables[idx] = (
            inv[polar],
            kinds,
            torch.where(atoms >= 0, inv[atoms.clamp(min=0)], -1),
            params,
            rings,
        )
    return tables


def _polar_atom_mask(pbt) -> torch.Tensor:
    mask = np.zeros(pbt.atom_types.shape, dtype=bool)
    for i, bt in enumerate(pbt.active_block_types):
        hb = bt.hbbt_params
        mask[i, hb.don_hvy_inds] = True
        mask[i, hb.acc_inds] = True
    return torch.from_numpy(mask).to(pbt.device, non_blocking=True)


def _atom_to_polar(polar, n_atoms):
    inds = polar.new_full((n_atoms,), -1)
    inds[polar] = torch.arange(polar.numel(), device=polar.device)
    return inds


def _lk_ball_term(shared, pose_stack, param_db):
    return _get_shared(
        shared, "lk_ball_term", _prepared_term, LKBallEnergyTerm, pose_stack, param_db
    )


def build_live_lk_ball_data(
    pose_stack: PoseStack,
    ligand_block: int,
    param_db: ParameterDatabase,
    *,
    sidechain_blocks: tuple[int, ...] = (),
    movable_atoms: Sequence[int] | None = None,
    extra_blocks: tuple[int, ...] = (),
    ligand_atom_maps: dict | None = None,
    _shared: _SharedReceptorTerms | None = None,
) -> LiveLKBallData:
    """Build movable water topology and one fixed-receptor cell structure."""
    dev = pose_stack.device
    moving, is_q = live_query_atoms(
        pose_stack,
        ligand_block,
        sidechain_blocks,
        extra_blocks,
        movable_atoms,
        "LK-ball",
        None if _shared is None else _shared.moving,
    )
    term = _lk_ball_term(_shared, pose_stack, param_db)
    tp = _pack_type_params(term)
    ref_w = _get_shared(
        _shared, "reference_waters", _generate_reference_waters, pose_stack, term
    )
    derived = _get_shared(_shared, "derived_atoms", derived_atom_indices, pose_stack)
    pbt = pose_stack.packed_block_types
    is_h = pbt.hbpbt_params.is_hydrogen.to(torch.bool)

    atypes, hyds, btables = [], [], []
    for src, off in zip(moving.source_blocks, moving.compact_offsets):
        ti = int(pose_stack.block_type_ind64[0, src])
        na = pbt.active_block_types[ti].n_atoms
        atypes.append(pbt.atom_types[ti, :na].to(torch.int64))
        hyds.append(is_h[ti, :na])
        bp, _, *topo = _ligand_water_topology(pose_stack, src, term, derived)
        if movable_atoms is not None:
            keep = is_q[bp + off].nonzero().flatten()
            bp = bp[keep]
            topo = [t[keep] for t in topo]
        bk, ba, bpar, br = topo
        atoms = torch.where(ba >= 0, ba + off, -1)
        btables.append((bp + off, bk, atoms, bpar, br))
    lig_types = torch.cat(atypes)
    wtables = tuple(torch.cat(r) for r in zip(*btables, strict=True))
    heavy_mask = is_q & ~torch.cat(hyds)

    def lig_tables(waters, types, heavy):
        return (
            *waters,
            tp[types],
            torch.nonzero(heavy).squeeze(1),
            _atom_to_polar(waters[0], moving.n_atoms),
        )

    atom, _, bt, loc = pose_atom_table(pose_stack)
    hrows = ((moving.atom_map[atom] < 0) & ~is_h[bt, loc]).nonzero().flatten()
    atom = atom[hrows]
    bt = bt[hrows]
    loc = loc[hrows]
    if not atom.numel():
        raise ValueError("pose contains no receptor heavy atoms")
    rec_c = pose_stack.coords.reshape(-1, 3)[atom].to(torch.float64)
    rec_pol = torch.nonzero(_polar_atom_mask(pbt)[bt, loc]).squeeze(1)
    gp = term._lk_ball_global_params.to(torch.float64).contiguous()
    cells = _lk_ball_cells(rec_c, rec_pol, float(gp[0, 4]))

    v_waters = {}
    if ligand_atom_maps:
        lw = atypes[0].numel()
        n_lig_polar = int((wtables[0] < lw).sum())
        shared = tuple(r[n_lig_polar:] for r in wtables)
        for idx, rows in ligand_variant_waters(
            pose_stack, ligand_block, term, ligand_atom_maps
        ).items():
            waters = tuple(torch.cat((r, k)) for r, k in zip(rows, shared, strict=True))
            am = ligand_atom_maps[idx].to(device=dev, dtype=torch.int64)
            pres = am >= 0
            types = lig_types.clone()
            types[:lw][pres] = pbt.atom_types[idx, am[pres]].long()
            heavy = heavy_mask.clone()
            heavy[:lw] = is_q[:lw] & pres & ~is_h[idx, am.clamp(min=0)]
            v_waters[idx] = lig_tables(waters, types, heavy)
        pad_variant_tables(v_waters, (-1, 0, 0, 0, 0, 0, -1, -1))
    return LiveLKBallData(
        n_ligand_atoms=moving.n_atoms,
        **LiveLKBallData._initial_tables(*lig_tables(wtables, lig_types, heavy_mask)),
        receptor_coords=rec_c.contiguous(),
        receptor_params=tp[pbt.atom_types[bt, loc].to(torch.int64)],
        receptor_waters=ref_w[atom],
        receptor_polar_atoms=rec_pol.contiguous(),
        **cells,
        global_params=gp,
        variant_waters=v_waters,
    )


def set_lk_ball_pose_variants(
    data: LiveLKBallData, block_types, slot_of=None, *, validate: bool = True
) -> None:
    """Point the kernel's ligand atom and water tables at each pose's own bound form."""
    if data.variant_waters:
        tables = data._stack_variants(
            data.variant_waters, block_types, "water topology", validate=validate
        )
        data._set_pose_tables(tables, slot_of)


_live_lk_ball_op = _live_operator(
    _live_lk_ball_kernel, _LK_BALL_FIELDS, with_cell_list=True
)
_live_lk_ball_energy_op = _live_operator(
    _live_lk_ball_energy_kernel, _LK_BALL_FIELDS, with_cell_list=True
)


def score_ligand_lk_ball(
    data: LiveLKBallData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    """Return four unweighted live LK-ball channels for each ligand pose."""
    return live_energy(
        _live_lk_ball_op,
        data,
        ligand_coords,
        "LK-ball",
        energy_op=_live_lk_ball_energy_op,
    )


def score_ligand_lk_ball_with_gradients(
    data: LiveLKBallData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unweighted channels and analytic per-channel Cartesian gradients."""
    return _live_energy_with_gradients(_live_lk_ball_op, data, ligand_coords, "LK-ball")
