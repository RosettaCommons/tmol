"""Live ligand--receptor hydrogen bonds for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import torch

from tmol.database import ParameterDatabase
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._standard_terms import HBondEnergyTerm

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
from ._movable import ligand_variants, live_query_atoms
from .potentials.compiled import (
    live_hbond as _live_hbond_kernel,
    live_hbond_energy as _live_hbond_energy_kernel,
)


@dataclass(frozen=True)
class LiveHBondData(LiveData):
    """One shared rigid-receptor hbond structure and one ligand topology."""

    _variant_fields = (
        "ligand_donor_atoms",
        "ligand_donor_types",
        "ligand_acceptor_atoms",
        "ligand_acceptor_types",
    )
    _float64_fields: ClassVar[frozenset] = frozenset({"pair_polynomials"})

    n_ligand_atoms: int
    receptor_donors: torch.Tensor
    receptor_donor_types: torch.Tensor
    receptor_acceptors: torch.Tensor
    receptor_acceptor_types: torch.Tensor
    ligand_donor_atoms: torch.Tensor
    ligand_donor_types: torch.Tensor
    ligand_acceptor_atoms: torch.Tensor
    ligand_acceptor_types: torch.Tensor
    cell_origin: torch.Tensor
    cell_dims: torch.Tensor
    receptor_donor_cell_offsets: torch.Tensor
    receptor_donor_cell_indices: torch.Tensor
    receptor_acceptor_cell_offsets: torch.Tensor
    receptor_acceptor_cell_indices: torch.Tensor
    pair_params: torch.Tensor
    pair_polynomials: torch.Tensor
    global_params: torch.Tensor
    variant_sites: dict = field(default_factory=dict, compare=False, repr=False)

    def _rebuild_cell_lists(self, values: dict[str, Any]) -> None:
        max_ha_dis = float(values["global_params"][0, 5])
        (
            values["cell_origin"],
            values["cell_dims"],
            values["receptor_donor_cell_offsets"],
            values["receptor_donor_cell_indices"],
            values["receptor_acceptor_cell_offsets"],
            values["receptor_acceptor_cell_indices"],
        ) = _hbond_cell_lists(
            values["receptor_donors"], values["receptor_acceptors"], max_ha_dis
        )


def _hbond_cell_lists(
    receptor_donors: torch.Tensor,
    receptor_acceptors: torch.Tensor,
    max_ha_dis: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    anchors = torch.cat((receptor_donors[:, 1], receptor_acceptors[:, 0]))
    cell_origin, cell_dims = cell_grid(anchors, max_ha_dis)
    donor_offsets, donor_indices = build_cell_list(
        receptor_donors[:, 1], cell_origin, cell_dims, max_ha_dis
    )
    acceptor_offsets, acceptor_indices = build_cell_list(
        receptor_acceptors[:, 0], cell_origin, cell_dims, max_ha_dis
    )
    return (
        cell_origin.contiguous(),
        cell_dims.contiguous(),
        donor_offsets,
        donor_indices,
        acceptor_offsets,
        acceptor_indices,
    )


def _padded_variant_tables(base, variant_sites, width):
    """Full ligand+sidechain site rows per block type, padded to one width."""
    donor_atoms, donor_types, acceptor_atoms, acceptor_types = base
    keep_d, keep_a = donor_atoms[:, 0] >= width, acceptor_atoms[:, 0] >= width
    tables = {
        index: (
            torch.cat((v_da, donor_atoms[keep_d])),
            torch.cat((v_dt, donor_types[keep_d])),
            torch.cat((v_aa, acceptor_atoms[keep_a])),
            torch.cat((v_at, acceptor_types[keep_a])),
        )
        for index, (v_da, v_dt, v_aa, v_at) in variant_sites.items()
    }
    pad_variant_tables(tables, (0, -1, 0, -1))
    return tables


def _hbond_sites(pose_stack: PoseStack, derived: torch.Tensor):
    """Every donor ``(heavy, H, type)`` and acceptor ``(A, base, base0, type)``."""
    params = pose_stack.packed_block_types.hbpbt_params
    block_types = pose_stack.block_type_ind64[0]
    blocks = torch.nonzero(block_types >= 0).squeeze(1)
    types = block_types[blocks]
    offsets = pose_stack.block_coord_offset64[0, blocks]
    device = block_types.device

    def sites(n_per_tile, atom_inds, site_types):
        n_tiles, width = atom_inds.shape[1:]
        tiles = torch.arange(n_tiles, device=device) * HBondEnergyTerm.tile_size
        chosen = torch.arange(width, device=device) < n_per_tile[types].unsqueeze(-1)
        atoms = offsets[:, None, None] + tiles[None, :, None] + atom_inds[types]
        sel = chosen.nonzero(as_tuple=True)
        return atoms[sel].long(), site_types[types][sel].long()

    hydrogen, donor_type = sites(
        params.tile_n_donH, params.tile_donH_inds, params.tile_donorH_type
    )
    acceptor, acceptor_type = sites(
        params.tile_n_acc, params.tile_acc_inds, params.tile_acceptor_type
    )
    donor = derived[hydrogen, 0]
    base, base0 = derived[acceptor, 1], derived[acceptor, 2]
    if bool((donor < 0).any() | (base < 0).any() | (base0 < 0).any()):
        raise RuntimeError("hbond base generation returned no base atom")
    return (donor, hydrogen, donor_type), (acceptor, base, base0, acceptor_type)


def ligand_variant_sites(
    pose_stack: PoseStack,
    ligand_block: int,
    param_db: ParameterDatabase,
    atom_maps: dict,
) -> dict:
    """Each bound form's own ligand hbond sites, in movable-slot indices."""
    _prepared_term(HBondEnergyTerm, pose_stack, param_db)
    sites = {}
    for index, variant, inverse in ligand_variants(pose_stack, ligand_block, atom_maps):
        (donor, hydrogen, donor_type), (acceptor, base, base0, acceptor_type) = (
            _hbond_sites(variant, derived_atom_indices(variant))
        )
        sites[index] = (
            torch.stack((inverse[donor], inverse[hydrogen]), 1),
            donor_type.to(torch.int64),
            torch.stack((inverse[acceptor], inverse[base], inverse[base0]), 1),
            acceptor_type.to(torch.int64),
        )
    return sites


def build_live_hbond_data(
    pose_stack: PoseStack,
    ligand_block: int,
    param_db: ParameterDatabase,
    *,
    sidechain_blocks: tuple[int, ...] = (),
    movable_atoms: Sequence[int] | None = None,
    extra_blocks: tuple[int, ...] = (),
    ligand_atom_maps: dict | None = None,
    _shared: _SharedReceptorTerms | None = None,
) -> LiveHBondData:
    """Build movable-atom topology and shared fixed-receptor hbond cells."""
    moving, is_query = live_query_atoms(
        pose_stack,
        ligand_block,
        sidechain_blocks,
        extra_blocks,
        movable_atoms,
        "hbond",
        _shared.moving if _shared is not None else None,
    )
    term = _get_shared(
        _shared, "hbond_term", _prepared_term, HBondEnergyTerm, pose_stack, param_db
    )
    derived = _get_shared(_shared, "derived_atoms", derived_atom_indices, pose_stack)
    (donor, hydrogen, donor_type), (acceptor, base, base0, acceptor_type) = (
        _hbond_sites(pose_stack, derived)
    )

    donor_atoms = torch.stack((donor, hydrogen), 1)
    acceptor_atoms = torch.stack((acceptor, base, base0), 1)
    compact_donors = moving.atom_map[donor_atoms]
    compact_acceptors = moving.atom_map[acceptor_atoms]
    d, h = compact_donors.unbind(1)
    a, b, b0 = compact_acceptors.unbind(1)
    donor_fixed, acceptor_fixed = h < 0, a < 0
    donor_mine = (d >= 0) & is_query[d.clamp_min(0)]
    acceptor_mine = (a >= 0) & is_query[a.clamp_min(0)]
    bad_fixed, bad_moving = torch.stack(
        (
            (donor_fixed & (d >= 0)).any()
            | (acceptor_fixed & ((b >= 0) | (b0 >= 0))).any(),
            (donor_mine & (h < 0)).any() | (acceptor_mine & ((b < 0) | (b0 < 0))).any(),
        )
    ).tolist()
    if bad_fixed:
        raise ValueError("receptor hbond base points into the moving blocks")
    if bad_moving:
        raise ValueError("movable hbond geometry crosses a block boundary")

    donor_fixed, acceptor_fixed, donor_mine, acceptor_mine = (
        mask.nonzero().flatten()
        for mask in (donor_fixed, acceptor_fixed, donor_mine, acceptor_mine)
    )
    coords = pose_stack.coords.reshape(-1, 3).detach().to(torch.float64)
    receptor_donors = coords[donor_atoms[donor_fixed]]
    receptor_acceptors = coords[acceptor_atoms[acceptor_fixed]]

    pair_params, pair_polynomials, global_params = term._param_tables(torch.float64)
    max_ha_dis = float(global_params[0, 5])
    if not (max_ha_dis > 0):
        raise RuntimeError("hbond max H--A distance must be positive")

    (
        cell_origin,
        cell_dims,
        donor_offsets,
        donor_cell_indices,
        acceptor_offsets,
        acceptor_cell_indices,
    ) = _hbond_cell_lists(receptor_donors, receptor_acceptors, max_ha_dis)
    base_tables = (
        compact_donors[donor_mine],
        donor_type[donor_mine].to(torch.int64),
        compact_acceptors[acceptor_mine],
        acceptor_type[acceptor_mine].to(torch.int64),
    )
    variant_tables = (
        _padded_variant_tables(
            base_tables,
            ligand_variant_sites(pose_stack, ligand_block, param_db, ligand_atom_maps),
            pose_stack.block_type(0, ligand_block).n_atoms,
        )
        if ligand_atom_maps
        else {}
    )
    return LiveHBondData(
        n_ligand_atoms=moving.n_atoms,
        receptor_donors=receptor_donors,
        receptor_donor_types=donor_type[donor_fixed],
        receptor_acceptors=receptor_acceptors,
        receptor_acceptor_types=acceptor_type[acceptor_fixed],
        ligand_donor_atoms=base_tables[0][None].contiguous(),
        ligand_donor_types=base_tables[1][None].contiguous(),
        ligand_acceptor_atoms=base_tables[2][None].contiguous(),
        ligand_acceptor_types=base_tables[3][None].contiguous(),
        variant_sites=variant_tables,
        cell_origin=cell_origin.to(torch.float64).contiguous(),
        cell_dims=cell_dims.contiguous(),
        receptor_donor_cell_offsets=donor_offsets,
        receptor_donor_cell_indices=donor_cell_indices,
        receptor_acceptor_cell_offsets=acceptor_offsets,
        receptor_acceptor_cell_indices=acceptor_cell_indices,
        pair_params=pair_params.detach().clone().contiguous(),
        pair_polynomials=pair_polynomials.detach().clone().contiguous(),
        global_params=global_params.detach().clone().contiguous(),
    )


def set_hbond_pose_variants(
    data: LiveHBondData, block_types, *, validate: bool = True
) -> None:
    """Point the kernel's ligand tables at each pose's own bound form."""
    if not data.variant_sites:
        return
    data._set_variant_tables(
        data._stack_variants(
            data.variant_sites, block_types, "hbond sites", validate=validate
        )
    )


def _live_hbond_op(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _live_hbond_kernel(
        ligand_coords.contiguous(),
        data.ligand_donor_atoms,
        data.ligand_donor_types,
        data.ligand_acceptor_atoms,
        data.ligand_acceptor_types,
        data.receptor_donors,
        data.receptor_donor_types,
        data.receptor_acceptors,
        data.receptor_acceptor_types,
        data.cell_origin,
        data.cell_dims,
        data.receptor_donor_cell_offsets,
        data.receptor_donor_cell_indices,
        data.receptor_acceptor_cell_offsets,
        data.receptor_acceptor_cell_indices,
        data.pair_params,
        data.pair_polynomials,
        data.global_params,
    )


def _live_hbond_energy_op(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    return _live_hbond_energy_kernel(
        ligand_coords.contiguous(),
        data.ligand_donor_atoms,
        data.ligand_donor_types,
        data.ligand_acceptor_atoms,
        data.ligand_acceptor_types,
        data.receptor_donors,
        data.receptor_donor_types,
        data.receptor_acceptors,
        data.receptor_acceptor_types,
        data.cell_origin,
        data.cell_dims,
        data.receptor_donor_cell_offsets,
        data.receptor_donor_cell_indices,
        data.receptor_acceptor_cell_offsets,
        data.receptor_acceptor_cell_indices,
        data.pair_params,
        data.pair_polynomials,
        data.global_params,
    )


def score_ligand_hbond(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    """Return unweighted live interface hbond energy for every ligand pose."""
    return live_energy(
        _live_hbond_op,
        data,
        ligand_coords,
        "hbond",
        energy_op=_live_hbond_energy_op,
    )


def score_ligand_hbond_with_gradients(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unweighted live hbond energies and analytic ligand gradients."""
    validate_ligand_coords(ligand_coords, data.n_ligand_atoms, "hbond")
    with torch.no_grad():
        return _live_hbond_op(data, ligand_coords.detach())
