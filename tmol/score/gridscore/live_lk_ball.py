"""Live ligand--receptor LK-ball terms for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from tmol_core.scoring.lk_ball import LK_BALL_TYPE_FIELDS, lk_ball_type_columns

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.plan import pose_score_inputs
from tmol._load_ext import _load_bridge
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
    build_cell_list,
    cell_grid,
    derived_atom_indices,
    live_energy,
    validate_ligand_coords,
    pad_variant_tables,
)
from ._movable import ligand_variants, live_query_atoms, pose_atom_table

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
    #: Ligand atom and water tables for each possible block type,
    #: in movable slots and padded to one width; empty for one molecule.
    variant_waters: dict = field(default_factory=dict, compare=False, repr=False)

    def _set_pose_tables(self, tables, slot_of):
        if slot_of is not None:
            polar = tables[0].to(slot_of.device)
            if bool(((polar >= 0) & (slot_of[polar.clamp(min=0)] < 0)).any()):
                raise ValueError("an LK-ball polar atom is not grid-scored")
        self._set_variant_tables(tables)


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
    water_gen_global_params = term._lk_ball_water_gen_global_params
    if water_distance is not None:
        # Assign the Rosetta grid distance after promotion so fp64 grid builds
        # do not inherit a rounded float32 representation of 2.65 A.
        water_gen_global_params = water_gen_global_params.to(torch.float64).clone()
        water_gen_global_params[:, 0] = water_distance
    coords = pose_stack.coords.reshape(-1, 3).double().contiguous()
    params = _float64_parameters(
        term._water_parameters(pose_stack, pbt.hbpbt_params, water_gen_global_params)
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
    default_distance = float(
        term._lk_ball_water_gen_global_params.to(torch.float64)[0, 0]
    )
    scale = water_distance / default_distance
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
    pbt = pose_stack.packed_block_types
    type_index = int(pose_stack.block_type_ind64[0, ligand_block])
    block_type = pbt.active_block_types[type_index]
    hb = block_type.hbbt_params
    n_atoms = block_type.n_atoms
    offset = int(pose_stack.block_coord_offset64[0, ligand_block])
    end = offset + n_atoms
    polar_atoms = sorted(set(hb.don_hvy_inds.tolist()) | set(hb.acc_inds.tolist()))
    polar = torch.tensor(polar_atoms, dtype=torch.int64, device="cpu")
    atom_to_polar = torch.full((n_atoms,), -1, dtype=torch.int64, device="cpu")
    if polar.numel():
        atom_to_polar[polar] = torch.arange(
            polar.shape[0], dtype=torch.int64, device="cpu"
        )
    kinds = torch.zeros((polar.shape[0], MAX_N_WATER), dtype=torch.int64, device="cpu")
    atoms = torch.full(
        (polar.shape[0], MAX_N_WATER, 3), -1, dtype=torch.int64, device="cpu"
    )
    params = torch.zeros(
        (polar.shape[0], MAX_N_WATER, 3), dtype=torch.float64, device="cpu"
    )
    rings = torch.zeros((polar.shape[0], MAX_N_WATER), dtype=torch.int64, device="cpu")

    water_globals = term._lk_ball_water_gen_global_params[0].tolist()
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
            atoms[polar_site, slot, :2] = torch.tensor(
                (donor, hydrogen), dtype=torch.int64, device="cpu"
            )
            params[polar_site, slot, 0] = water_dist

    # These loops fill CPU topology tables. Read the block's base atoms and
    # torsion parameters once, rather than synchronizing for each water slot.
    bases = derived_atom_inds[offset:end, 1:3].tolist()
    torsions = {
        i: values.tolist()
        for i, values in enumerate(
            _water_torsions(term.ljlk_param_resolver.global_params), start=1
        )
    }
    acceptors = {}
    for tile in range(hb.tile_n_acc.shape[0]):
        for site in range(int(hb.tile_n_acc[tile])):
            acceptor = tile * term.tile_size + int(hb.tile_acc_inds[tile, site])
            acceptors[acceptor] = (
                int(hb.tile_acceptor_hybridization[tile, site]),
                int(hb.tile_acceptor_n_attached_H[tile, site]),
            )
    for acceptor in hb.acc_inds.tolist():
        hybridization, water_offset = acceptors[int(acceptor)]
        base, base0 = bases[int(acceptor)]
        if base < 0 or base0 < 0 or base == base0:
            continue
        if not (offset <= base < end and offset <= base0 < end):
            raise ValueError(
                "ligand acceptor water geometry crosses a block boundary; "
                "live grid LK-ball cannot represent it"
            )
        if hybridization not in torsions:
            raise RuntimeError("ligand acceptor has unsupported hybridization")
        polar_site = int(atom_to_polar[int(acceptor)])
        for water_index, torsion in enumerate(torsions[hybridization]):
            slot = water_offset + water_index
            if not 0 <= slot < MAX_N_WATER:
                raise RuntimeError("ligand acceptor water slot exceeds MAX_N_WATER")
            if int(kinds[polar_site, slot]) != 0:
                raise RuntimeError("ligand acceptor water topology is inconsistent")
            kinds[polar_site, slot] = 2
            atoms[polar_site, slot] = torch.tensor(
                (int(acceptor), base - offset, base0 - offset),
                dtype=torch.int64,
                device="cpu",
            )
            params[polar_site, slot] = torch.tensor(
                (water_dist, float(water_globals[hybridization]), float(torsion)),
                dtype=torch.float64,
                device="cpu",
            )
            rings[polar_site, slot] = int(hybridization == 3)
    # The slot assignment above is scalar bookkeeping over numpy tile tables,
    # so it stays on the host; only its result reaches the pose's device.
    device = pose_stack.device
    return tuple(
        t.to(device, non_blocking=device.type == "cuda")
        for t in (polar, atom_to_polar, kinds, atoms, params, rings)
    )


def ligand_variant_waters(
    pose_stack: PoseStack,
    ligand_block: int,
    term: LKBallEnergyTerm,
    atom_maps: dict,
) -> dict:
    """Each bound form's ligand polar sites and waters, in movable slots.

    Losing a hydrogen takes its donor water with it and leaves the acceptor
    behind with a different water set, so each form's topology is read off a
    one-block pose of its own and mapped back onto the shared slots.
    """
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


def _polar_atom_mask(pbt, block_types: torch.Tensor) -> torch.Tensor:
    """``[block type, atom]`` mask of hbond donor heavy atoms and acceptors."""
    mask = torch.zeros(pbt.atom_types.shape, dtype=torch.bool, device="cpu")
    for index in block_types.unique().tolist():
        hb = pbt.active_block_types[index].hbbt_params
        mask[
            index, torch.as_tensor(hb.don_hvy_inds, dtype=torch.int64, device="cpu")
        ] = True
        mask[index, torch.as_tensor(hb.acc_inds, dtype=torch.int64, device="cpu")] = (
            True
        )
    return mask.to(block_types.device)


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
    """Build movable water topology and one fixed-receptor cell structure.

    ``movable_atoms`` are the compact-pose atoms that move (all ligand atoms by
    default; required with ``sidechain_blocks``).
    """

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

    def _make_lk_ball_term():
        lk_ball = LKBallEnergyTerm(param_db, device=device)
        lk_ball.setup_packed_block_types(pose_stack.packed_block_types)
        return lk_ball

    term = _get_shared(_shared, "lk_ball_term", _make_lk_ball_term)
    type_params = _pack_type_params(term)
    reference_waters = _get_shared(
        _shared,
        "reference_waters",
        lambda: _generate_reference_waters(pose_stack, term),
    )
    derived = _get_shared(
        _shared, "derived_atoms", lambda: derived_atom_indices(pose_stack)
    )
    pbt = pose_stack.packed_block_types
    is_hydrogen = pbt.hbpbt_params.is_hydrogen.to(torch.bool)

    # Moving atoms and their water topology, block by block of the compact pose.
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
        block_kinds, block_atoms, block_params, block_rings = topology
        polar.append(block_polar + offset)
        kinds.append(block_kinds)
        water_atoms.append(torch.where(block_atoms >= 0, block_atoms + offset, -1))
        water_params.append(block_params)
        rings.append(block_rings)
    ligand_width = pose_stack.block_type(0, ligand_block).n_atoms
    ligand_atom_types = torch.cat(atom_types)
    ligand_polar_atoms = torch.cat(polar).contiguous()
    ligand_atom_to_polar = _atom_to_polar(ligand_polar_atoms, moving.n_atoms)
    heavy_mask = is_query & ~torch.cat(hydrogens)
    ligand_heavy_atoms = torch.nonzero(heavy_mask).squeeze(1)
    water_tables = tuple(
        torch.cat(rows) for rows in (kinds, water_atoms, water_params, rings)
    )

    # Fixed receptor heavy atoms, with their reference waters and polar flag.
    atom, _, block_type, local = pose_atom_table(pose_stack)
    heavy = (moving.atom_map[atom] < 0) & ~is_hydrogen[block_type, local]
    atom, block_type, local = atom[heavy], block_type[heavy], local[heavy]
    if not atom.numel():
        raise ValueError("pose contains no receptor heavy atoms")
    receptor_coords = pose_stack.coords.reshape(-1, 3)[atom].to(torch.float64)
    receptor_polar_atoms = torch.nonzero(
        _polar_atom_mask(pbt, block_type)[block_type, local]
    ).squeeze(1)

    global_params = term._lk_ball_global_params.to(torch.float64).contiguous()
    cutoff = float(global_params[0, 4])
    cell_origin, cell_dims = cell_grid(receptor_coords, cutoff)
    atom_offsets, atom_indices = build_cell_list(
        receptor_coords,
        cell_origin,
        cell_dims,
        cutoff,
        label="receptor LK-ball atom",
    )
    polar_offsets, polar_indices = build_cell_list(
        receptor_coords[receptor_polar_atoms],
        cell_origin,
        cell_dims,
        cutoff,
        receptor_polar_atoms,
        "receptor LK-ball atom",
    )
    variant_waters = {}
    if ligand_atom_maps:
        n_ligand_polar = int((ligand_polar_atoms < ligand_width).sum())
        shared = tuple(
            row[n_ligand_polar:] for row in (ligand_polar_atoms, *water_tables)
        )
        for index, rows in ligand_variant_waters(
            pose_stack, ligand_block, term, ligand_atom_maps
        ).items():
            # Keep the fixed sidechain rows after the ligand's own polar sites.
            polar, *waters = (
                torch.cat((row, keep)) for row, keep in zip(rows, shared, strict=True)
            )
            # The exact kernel reads all eight tables by the same pose index.
            # A bound form can lose a hydrogen and retype its heavy donor.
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
                polar,
                *waters,
                type_params[types],
                torch.nonzero(heavy).squeeze(1),
                _atom_to_polar(polar, moving.n_atoms),
            )
        # Negative atom indices skip padded sites in exact scoring. Grid
        # interpolation also needs zero water kinds for these slots.
        pad_variant_tables(variant_waters, (-1, 0, 0, 0, 0, 0, -1, -1))
    return LiveLKBallData(
        n_ligand_atoms=moving.n_atoms,
        # One table row: every pose holds this ligand.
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
    """Point the kernel's ligand atom and water tables at each pose's own bound form.

    ``block_types`` may be a device tensor; ``validate=False`` skips the
    block-type check when the caller has already made it.
    """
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
    from .potentials.compiled import live_lk_ball

    return live_lk_ball(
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

    return live_energy(_live_lk_ball_op, data, ligand_coords, "LK-ball")


def score_ligand_lk_ball_with_gradients(
    data: LiveLKBallData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unweighted channels and analytic per-channel Cartesian gradients."""

    validate_ligand_coords(ligand_coords, data.n_ligand_atoms, "LK-ball")
    with torch.no_grad():
        return _live_lk_ball_op(data, ligand_coords.detach())
