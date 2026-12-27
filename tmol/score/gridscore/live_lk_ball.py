"""Live ligand--receptor LK-ball terms for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from tmol_core.scoring.lk_ball import LK_BALL_TYPE_FIELDS, lk_ball_type_columns

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.plan import pose_score_inputs
from tmol._load_ext import _load_bridge
from tmol.utility._device import _numpy_from_tensors
from tmol.score.common._scoring_module import _float64_parameters
from tmol.score._standard_terms import (
    _water_inputs,
    LKBallEnergyTerm,
    _water_torsions,
)

from ._common import (
    LiveData,
    _SharedReceptorTerms,
    _get_shared,
    _prepared_term,
    build_cell_list,
    cell_grid,
    derived_atom_indices,
    live_energy,
    pad_variant_tables,
    validate_ligand_coords,
)
from ._movable import ligand_variants, live_query_atoms, pose_atom_table
from .potentials.compiled import (
    live_lk_ball as _live_lk_ball_kernel,
    live_lk_ball_energy as _live_lk_ball_energy_kernel,
)

MAX_N_WATER = 4


@dataclass(frozen=True)
class LiveLKBallData(LiveData):
    """One shared rigid-receptor LK-ball structure and ligand topology."""

    _water_fields = (
        "ligand_polar_atoms",
        "ligand_water_kinds",
        "ligand_water_atoms",
        "ligand_water_params",
        "ligand_water_is_ring",
    )
    _variant_fields = (
        *_water_fields,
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
        (
            values["cell_origin"],
            values["cell_dims"],
            values["receptor_cell_offsets"],
            values["receptor_cell_indices"],
            values["receptor_polar_cell_offsets"],
            values["receptor_polar_cell_indices"],
        ) = _lk_ball_cell_lists(
            values["receptor_coords"], values["receptor_polar_atoms"], cutoff
        )


def _lk_ball_cell_lists(
    receptor_coords: torch.Tensor,
    receptor_polar_atoms: torch.Tensor,
    cutoff: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    cell_origin, cell_dims = cell_grid(receptor_coords, cutoff)
    atom_offsets, atom_indices = build_cell_list(
        receptor_coords, cell_origin, cell_dims, cutoff, label="receptor LK-ball atom"
    )
    polar_offsets, polar_indices = build_cell_list(
        receptor_coords[receptor_polar_atoms],
        cell_origin,
        cell_dims,
        cutoff,
        receptor_polar_atoms,
        "receptor LK-ball atom",
    )
    return (
        cell_origin.contiguous(),
        cell_dims.contiguous(),
        atom_offsets,
        atom_indices,
        polar_offsets,
        polar_indices,
    )


def _pack_type_params(term: LKBallEnergyTerm) -> torch.Tensor:
    params = term.ljlk_param_resolver.type_params
    fields = {
        name: getattr(params, name).to(dtype=torch.float64)
        for name in LK_BALL_TYPE_FIELDS
    }
    return torch.stack(lk_ball_type_columns(fields), dim=1).contiguous()


def _generate_reference_waters(
    pose_stack: PoseStack,
    term: LKBallEnergyTerm,
    *,
    water_distance: float | None = None,
) -> torch.Tensor:
    pbt = pose_stack.packed_block_types
    water_globals = term._lk_ball_water_gen_global_params
    if water_distance is not None:
        # Assign Rosetta grid distance after fp64 promotion to avoid fp32 rounding.
        water_globals = water_globals.to(torch.float64).clone()
        water_globals[:, 0] = water_distance
    coords = pose_stack.coords.reshape(-1, 3).double().contiguous()
    params = _float64_parameters(
        term._water_parameters(pose_stack, pbt.hbpbt_params, water_globals)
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
    """Rescale precomputed reference waters radially from each parent atom."""
    scale = water_distance / float(term._lk_ball_water_gen_global_params[0, 0])
    coords = pose_stack.coords.reshape(-1, 3).to(
        device=reference_waters.device, dtype=torch.float64
    )
    return coords[:, None, :] + scale * (reference_waters - coords[:, None, :])


def _ligand_water_topology(
    pose_stack: PoseStack,
    ligand_block: int,
    term: LKBallEnergyTerm,
    derived_atom_inds: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    block_type = pose_stack.block_type(0, ligand_block)
    hb, n_atoms = block_type.hbbt_params, block_type.n_atoms
    offset = int(pose_stack.block_coord_offset64[0, ligand_block])
    end = offset + n_atoms
    polar = np.union1d(hb.don_hvy_inds, hb.acc_inds).astype(np.int64, copy=False)
    atom_to_polar = np.full(n_atoms, -1, dtype=np.int64)
    atom_to_polar[polar] = np.arange(polar.size)
    kinds = np.zeros((polar.size, MAX_N_WATER), dtype=np.int64)
    atoms = np.full((*kinds.shape, 3), -1, dtype=np.int64)
    params = np.zeros(atoms.shape, dtype=np.float64)
    rings = np.zeros_like(kinds)

    water_globals, bases, *torsions = _numpy_from_tensors(
        term._lk_ball_water_gen_global_params[0],
        derived_atom_inds[offset:end, 1:3],
        *_water_torsions(term.ljlk_param_resolver.global_params),
    )
    water_dist = float(water_globals[0])
    for tile in range(hb.tile_n_donH.shape[0]):
        for site in range(int(hb.tile_n_donH[tile])):
            hydrogen = tile * term.tile_size + int(hb.tile_donH_inds[tile, site])
            donor = int(hb.tile_donH_hvy_inds[tile, site])
            slot = int(hb.tile_which_donH_of_donH_hvy[tile, site])
            if not (0 <= donor < n_atoms and 0 <= hydrogen < n_atoms):
                raise RuntimeError("ligand donor water geometry is not block-local")
            if not 0 <= slot < MAX_N_WATER:
                raise RuntimeError("ligand donor water slot exceeds MAX_N_WATER")
            polar_site = int(atom_to_polar[donor])
            if polar_site < 0 or int(kinds[polar_site, slot]) != 0:
                raise RuntimeError("ligand donor water topology is inconsistent")
            kinds[polar_site, slot] = 1
            atoms[polar_site, slot, :2] = (donor, hydrogen)
            params[polar_site, slot, 0] = water_dist

    acceptors = {
        tile * term.tile_size
        + int(hb.tile_acc_inds[tile, site]): (
            int(hb.tile_acceptor_hybridization[tile, site]),
            int(hb.tile_acceptor_n_attached_H[tile, site]),
        )
        for tile in range(hb.tile_n_acc.shape[0])
        for site in range(int(hb.tile_n_acc[tile]))
    }
    for acc in hb.acc_inds.tolist():
        acceptor = int(acc)
        hybridization, water_offset = acceptors[acceptor]
        base, base0 = bases[acceptor]
        if base < 0 or base0 < 0 or base == base0:
            continue
        if not (offset <= base < end and offset <= base0 < end):
            raise ValueError(
                "ligand acceptor water geometry crosses a block boundary; "
                "live grid LK-ball cannot represent it"
            )
        if not 1 <= hybridization <= len(torsions):
            raise RuntimeError("ligand acceptor has unsupported hybridization")
        polar_site = int(atom_to_polar[acceptor])
        for water_index, torsion in enumerate(torsions[hybridization - 1]):
            slot = water_offset + water_index
            if not 0 <= slot < MAX_N_WATER:
                raise RuntimeError("ligand acceptor water slot exceeds MAX_N_WATER")
            if int(kinds[polar_site, slot]) != 0:
                raise RuntimeError("ligand acceptor water topology is inconsistent")
            kinds[polar_site, slot] = 2
            atoms[polar_site, slot] = (acceptor, base - offset, base0 - offset)
            params[polar_site, slot] = (
                water_dist,
                water_globals[hybridization],
                torsion,
            )
            rings[polar_site, slot] = int(hybridization == 3)

    device = pose_stack.device
    return tuple(
        torch.from_numpy(t).to(device, non_blocking=device.type == "cuda")
        for t in (polar, atom_to_polar, kinds, atoms, params, rings)
    )


def ligand_variant_waters(
    pose_stack: PoseStack,
    ligand_block: int,
    term: LKBallEnergyTerm,
    atom_maps: dict,
) -> dict:
    """Each bound form's ligand polar sites and waters, in movable slots."""
    tables = {}
    for index, variant, inverse in ligand_variants(pose_stack, ligand_block, atom_maps):
        polar, _, kinds, atoms, params, rings = _ligand_water_topology(
            variant, 0, term, derived_atom_indices(variant)
        )
        tables[index] = (
            inverse[polar],
            kinds,
            torch.where(atoms >= 0, inverse[atoms.clamp(min=0)], -1),
            params,
            rings,
        )
    return tables


def _polar_atom_mask(pbt) -> torch.Tensor:
    """``[block type, atom]`` mask of hbond donor heavy atoms and acceptors."""
    mask = np.zeros(pbt.atom_types.shape, dtype=bool)
    for index, block in enumerate(pbt.active_block_types):
        hb = block.hbbt_params
        mask[index, hb.don_hvy_inds] = True
        mask[index, hb.acc_inds] = True
    return torch.from_numpy(mask).to(pbt.device, non_blocking=True)


def _atom_to_polar(polar, n_atoms):
    indices = polar.new_full((n_atoms,), -1)
    indices[polar] = torch.arange(polar.numel(), device=polar.device)
    return indices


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
    device = pose_stack.device
    moving, is_query = live_query_atoms(
        pose_stack,
        ligand_block,
        sidechain_blocks,
        extra_blocks,
        movable_atoms,
        "LK-ball",
        _shared.moving if _shared is not None else None,
    )
    term = _get_shared(
        _shared, "lk_ball_term", _prepared_term, LKBallEnergyTerm, pose_stack, param_db
    )
    type_params = _pack_type_params(term)
    reference_waters = _get_shared(
        _shared, "reference_waters", _generate_reference_waters, pose_stack, term
    )
    derived = _get_shared(_shared, "derived_atoms", derived_atom_indices, pose_stack)
    pbt = pose_stack.packed_block_types
    is_hydrogen = pbt.hbpbt_params.is_hydrogen.to(torch.bool)

    atom_types, hydrogens = [], []
    polar, kinds, water_atoms, water_params, rings = [], [], [], [], []
    for source, offset in zip(moving.source_blocks, moving.compact_offsets):
        type_index = int(pose_stack.block_type_ind64[0, source])
        n_atoms = pbt.active_block_types[type_index].n_atoms
        atom_types.append(pbt.atom_types[type_index, :n_atoms].to(torch.int64))
        hydrogens.append(is_hydrogen[type_index, :n_atoms])
        block_polar, _, *topology = _ligand_water_topology(
            pose_stack, source, term, derived
        )
        if movable_atoms is not None:
            keep = is_query[block_polar + offset].nonzero().flatten()
            block_polar = block_polar[keep]
            topology = [t[keep] for t in topology]
        b_kinds, b_atoms, b_params, b_rings = topology
        polar.append(block_polar + offset)
        kinds.append(b_kinds)
        water_atoms.append(torch.where(b_atoms >= 0, b_atoms + offset, -1))
        water_params.append(b_params)
        rings.append(b_rings)
    ligand_atom_types = torch.cat(atom_types)
    ligand_polar_atoms = torch.cat(polar).contiguous()
    ligand_atom_to_polar = _atom_to_polar(ligand_polar_atoms, moving.n_atoms)
    heavy_mask = is_query & ~torch.cat(hydrogens)
    ligand_heavy_atoms = torch.nonzero(heavy_mask).squeeze(1)
    water_tables = tuple(
        torch.cat(rows) for rows in (kinds, water_atoms, water_params, rings)
    )

    atom, _, block_type, local = pose_atom_table(pose_stack)
    heavy_rows = (
        ((moving.atom_map[atom] < 0) & ~is_hydrogen[block_type, local])
        .nonzero()
        .flatten()
    )
    atom, block_type, local = (
        atom[heavy_rows],
        block_type[heavy_rows],
        local[heavy_rows],
    )
    if not atom.numel():
        raise ValueError("pose contains no receptor heavy atoms")
    receptor_coords = pose_stack.coords.reshape(-1, 3)[atom].to(torch.float64)
    receptor_polar_atoms = torch.nonzero(
        _polar_atom_mask(pbt)[block_type, local]
    ).squeeze(1)

    global_params = term._lk_ball_global_params.to(torch.float64).contiguous()
    cutoff = float(global_params[0, 4])
    (
        cell_origin,
        cell_dims,
        atom_offsets,
        atom_indices,
        polar_offsets,
        polar_indices,
    ) = _lk_ball_cell_lists(receptor_coords, receptor_polar_atoms, cutoff)
    variant_waters = {}
    if ligand_atom_maps:
        ligand_width = atom_types[0].numel()
        n_ligand_polar = int((ligand_polar_atoms < ligand_width).sum())
        shared = tuple(
            row[n_ligand_polar:] for row in (ligand_polar_atoms, *water_tables)
        )
        for index, rows in ligand_variant_waters(
            pose_stack, ligand_block, term, ligand_atom_maps
        ).items():
            v_polar, *v_waters = (
                torch.cat((row, keep)) for row, keep in zip(rows, shared, strict=True)
            )
            atom_map = ligand_atom_maps[index].to(device=device, dtype=torch.int64)
            present = atom_map >= 0
            types = ligand_atom_types.clone()
            types[:ligand_width][present] = pbt.atom_types[
                index, atom_map[present]
            ].long()
            heavy = heavy_mask.clone()
            heavy[:ligand_width] = (
                is_query[:ligand_width]
                & present
                & ~is_hydrogen[index, atom_map.clamp(min=0)]
            )
            variant_waters[index] = (
                v_polar,
                *v_waters,
                type_params[types],
                torch.nonzero(heavy).squeeze(1),
                _atom_to_polar(v_polar, moving.n_atoms),
            )
        pad_variant_tables(variant_waters, (-1, 0, 0, 0, 0, 0, -1, -1))
    return LiveLKBallData(
        n_ligand_atoms=moving.n_atoms,
        ligand_atom_params=type_params[ligand_atom_types][None].contiguous(),
        ligand_heavy_atoms=ligand_heavy_atoms[None].contiguous(),
        ligand_polar_atoms=ligand_polar_atoms[None].contiguous(),
        ligand_atom_to_polar=ligand_atom_to_polar[None].contiguous(),
        ligand_water_kinds=water_tables[0][None].contiguous(),
        ligand_water_atoms=water_tables[1][None].contiguous(),
        ligand_water_params=water_tables[2][None].contiguous(),
        ligand_water_is_ring=water_tables[3][None].contiguous(),
        receptor_coords=receptor_coords.contiguous(),
        receptor_params=type_params[pbt.atom_types[block_type, local].to(torch.int64)],
        receptor_waters=reference_waters[atom],
        receptor_polar_atoms=receptor_polar_atoms.contiguous(),
        cell_origin=cell_origin.contiguous(),
        cell_dims=cell_dims,
        receptor_cell_offsets=atom_offsets,
        receptor_cell_indices=atom_indices,
        receptor_polar_cell_offsets=polar_offsets,
        receptor_polar_cell_indices=polar_indices,
        global_params=global_params,
        variant_waters=variant_waters,
    )


def set_lk_ball_pose_variants(
    data: LiveLKBallData, block_types, slot_of=None, *, validate: bool = True
) -> None:
    """Point the kernel's ligand atom and water tables at each pose's own bound form."""
    if not data.variant_waters:
        return
    tables = data._stack_variants(
        data.variant_waters, block_types, "water topology", validate=validate
    )
    data._set_pose_tables(tables, slot_of)


def _live_lk_ball_op(
    data: LiveLKBallData,
    ligand_coords: torch.Tensor,
    *,
    use_cell_list: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _live_lk_ball_kernel(
        ligand_coords.contiguous(),
        data.ligand_atom_params,
        data.ligand_heavy_atoms,
        data.ligand_polar_atoms,
        data.ligand_atom_to_polar,
        data.ligand_water_kinds,
        data.ligand_water_atoms,
        data.ligand_water_params,
        data.ligand_water_is_ring,
        data.receptor_coords,
        data.receptor_params,
        data.receptor_waters,
        data.cell_origin,
        data.cell_dims,
        data.receptor_cell_offsets,
        data.receptor_cell_indices,
        data.receptor_polar_cell_offsets,
        data.receptor_polar_cell_indices,
        data.global_params,
        use_cell_list,
    )


def _live_lk_ball_energy_op(
    data: LiveLKBallData,
    ligand_coords: torch.Tensor,
    *,
    use_cell_list: bool = True,
) -> torch.Tensor:
    return _live_lk_ball_energy_kernel(
        ligand_coords.contiguous(),
        data.ligand_atom_params,
        data.ligand_heavy_atoms,
        data.ligand_polar_atoms,
        data.ligand_atom_to_polar,
        data.ligand_water_kinds,
        data.ligand_water_atoms,
        data.ligand_water_params,
        data.ligand_water_is_ring,
        data.receptor_coords,
        data.receptor_params,
        data.receptor_waters,
        data.cell_origin,
        data.cell_dims,
        data.receptor_cell_offsets,
        data.receptor_cell_indices,
        data.receptor_polar_cell_offsets,
        data.receptor_polar_cell_indices,
        data.global_params,
        use_cell_list,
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
    validate_ligand_coords(ligand_coords, data.n_ligand_atoms, "LK-ball")
    with torch.no_grad():
        return _live_lk_ball_op(data, ligand_coords.detach())
