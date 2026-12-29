"""Live ligand--receptor hydrogen bonds for rigid-receptor grid scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import torch

from tmol.database import ParameterDatabase
from tmol.score._standard_terms import HBondEnergyTerm
from tmol_core.pose.pose_stack import PoseStack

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
from ._movable import ligand_variants, live_query_atoms
from .potentials.compiled import (
    live_hbond as _live_hbond_kernel,
    live_hbond_energy as _live_hbond_energy_kernel,
)

_HBOND_FIELDS = (
    *(
        f"ligand_{k}"
        for k in ("donor_atoms", "donor_types", "acceptor_atoms", "acceptor_types")
    ),
    *(
        f"receptor_{k}"
        for k in ("donors", "donor_types", "acceptors", "acceptor_types")
    ),
    "cell_origin",
    "cell_dims",
    "receptor_donor_cell_offsets",
    "receptor_donor_cell_indices",
    "receptor_acceptor_cell_offsets",
    "receptor_acceptor_cell_indices",
    "pair_params",
    "pair_polynomials",
    "global_params",
)


@dataclass(frozen=True)
class LiveHBondData(LiveData):
    """One shared rigid-receptor hbond structure and one ligand topology."""

    _variant_fields = _HBOND_FIELDS[:4]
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
        max_ha = float(values["global_params"][0, 5])
        values.update(
            _hbond_cells(
                values["receptor_donors"], values["receptor_acceptors"], max_ha
            )
        )


def _hbond_cells(donors: torch.Tensor, acceptors: torch.Tensor, max_ha: float):
    d, a = donors[:, 1], acceptors[:, 0]
    return _receptor_cells(
        torch.cat((d, a)), max_ha, receptor_donor=(d, None), receptor_acceptor=(a, None)
    )


def _padded_variant_tables(base, variant_sites, width):
    da, dt, aa, at = base
    kd, ka = da[:, 0] >= width, aa[:, 0] >= width
    tables = {
        i: (
            torch.cat((v_da, da[kd])),
            torch.cat((v_dt, dt[kd])),
            torch.cat((v_aa, aa[ka])),
            torch.cat((v_at, at[ka])),
        )
        for i, (v_da, v_dt, v_aa, v_at) in variant_sites.items()
    }
    pad_variant_tables(tables, (0, -1, 0, -1))
    return tables


def _hbond_sites(pose_stack: PoseStack, derived: torch.Tensor):
    p = pose_stack.packed_block_types.hbpbt_params
    bts = pose_stack.block_type_ind64[0]
    blocks = torch.nonzero(bts >= 0).squeeze(1)
    types, offs, dev = (
        bts[blocks],
        pose_stack.block_coord_offset64[0, blocks],
        bts.device,
    )

    def sites(n_per_tile, atom_inds, site_types):
        nt, w = atom_inds.shape[1:]
        tiles = torch.arange(nt, device=dev) * HBondEnergyTerm.tile_size
        chosen = torch.arange(w, device=dev) < n_per_tile[types].unsqueeze(-1)
        atoms = offs[:, None, None] + tiles[None, :, None] + atom_inds[types]
        sel = chosen.nonzero(as_tuple=True)
        return atoms[sel].long(), site_types[types][sel].long()

    h, dt = sites(p.tile_n_donH, p.tile_donH_inds, p.tile_donorH_type)
    a, at = sites(p.tile_n_acc, p.tile_acc_inds, p.tile_acceptor_type)
    d, b, b0 = derived[h, 0], derived[a, 1], derived[a, 2]
    if bool((d < 0).any() | (b < 0).any() | (b0 < 0).any()):
        raise RuntimeError("hbond base generation returned no base atom")
    return (d, h, dt), (a, b, b0, at)


def ligand_variant_sites(
    pose_stack: PoseStack,
    ligand_block: int,
    param_db: ParameterDatabase,
    atom_maps: dict,
) -> dict:
    """Each bound form's own ligand hbond sites, in movable-slot indices."""
    _prepared_term(HBondEnergyTerm, pose_stack, param_db)
    sites = {}
    for idx, var, inv in ligand_variants(pose_stack, ligand_block, atom_maps):
        (d, h, dt), (a, b, b0, at) = _hbond_sites(var, derived_atom_indices(var))
        sites[idx] = (
            torch.stack((inv[d], inv[h]), 1),
            dt.to(torch.int64),
            torch.stack((inv[a], inv[b], inv[b0]), 1),
            at.to(torch.int64),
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
    moving, is_q = live_query_atoms(
        pose_stack,
        ligand_block,
        sidechain_blocks,
        extra_blocks,
        movable_atoms,
        "hbond",
        None if _shared is None else _shared.moving,
    )
    term = _get_shared(
        _shared, "hbond_term", _prepared_term, HBondEnergyTerm, pose_stack, param_db
    )
    derived = _get_shared(_shared, "derived_atoms", derived_atom_indices, pose_stack)
    (donor, h, dt), (acc, base, base0, at) = _hbond_sites(pose_stack, derived)
    d_atoms, a_atoms = torch.stack((donor, h), 1), torch.stack((acc, base, base0), 1)
    cd, ca = moving.atom_map[d_atoms], moving.atom_map[a_atoms]
    (d, ch), (a, b, b0) = cd.unbind(1), ca.unbind(1)
    d_fix, a_fix = ch < 0, a < 0
    d_mine, a_mine = (d >= 0) & is_q[d.clamp_min(0)], (a >= 0) & is_q[a.clamp_min(0)]
    bad_fix, bad_mov = torch.stack(
        (
            (d_fix & (d >= 0)).any() | (a_fix & ((b >= 0) | (b0 >= 0))).any(),
            (d_mine & (ch < 0)).any() | (a_mine & ((b < 0) | (b0 < 0))).any(),
        )
    ).tolist()
    if bad_fix:
        raise ValueError("receptor hbond base points into the moving blocks")
    if bad_mov:
        raise ValueError("movable hbond geometry crosses a block boundary")

    d_fix = d_fix.nonzero().flatten()
    a_fix = a_fix.nonzero().flatten()
    d_mine = d_mine.nonzero().flatten()
    a_mine = a_mine.nonzero().flatten()
    coords = pose_stack.coords.reshape(-1, 3).detach().to(torch.float64)
    r_don, r_acc = coords[d_atoms[d_fix]], coords[a_atoms[a_fix]]
    pp, poly, gp = term._param_tables(torch.float64)
    max_ha = float(gp[0, 5])
    if not (max_ha > 0):
        raise RuntimeError("hbond max H--A distance must be positive")

    cells = _hbond_cells(r_don, r_acc, max_ha)
    base_t = (
        cd[d_mine],
        dt[d_mine].to(torch.int64),
        ca[a_mine],
        at[a_mine].to(torch.int64),
    )
    v_tables = (
        _padded_variant_tables(
            base_t,
            ligand_variant_sites(pose_stack, ligand_block, param_db, ligand_atom_maps),
            pose_stack.block_type(0, ligand_block).n_atoms,
        )
        if ligand_atom_maps
        else {}
    )
    return LiveHBondData(
        n_ligand_atoms=moving.n_atoms,
        receptor_donors=r_don,
        receptor_donor_types=dt[d_fix],
        receptor_acceptors=r_acc,
        receptor_acceptor_types=at[a_fix],
        **LiveHBondData._initial_tables(*base_t),
        variant_sites=v_tables,
        **cells,
        pair_params=pp.detach().clone().contiguous(),
        pair_polynomials=poly.detach().clone().contiguous(),
        global_params=gp.detach().clone().contiguous(),
    )


def set_hbond_pose_variants(
    data: LiveHBondData, block_types, *, validate: bool = True
) -> None:
    """Point the kernel's ligand tables at each pose's own bound form."""
    if data.variant_sites:
        data._set_variant_tables(
            data._stack_variants(
                data.variant_sites, block_types, "hbond sites", validate=validate
            )
        )


_live_hbond_op = _live_operator(_live_hbond_kernel, _HBOND_FIELDS)
_live_hbond_energy_op = _live_operator(_live_hbond_energy_kernel, _HBOND_FIELDS)


def score_ligand_hbond(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> torch.Tensor:
    """Return unweighted live interface hbond energy for every ligand pose."""
    return live_energy(
        _live_hbond_op, data, ligand_coords, "hbond", energy_op=_live_hbond_energy_op
    )


def score_ligand_hbond_with_gradients(
    data: LiveHBondData, ligand_coords: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unweighted live hbond energies and analytic ligand gradients."""
    return _live_energy_with_gradients(_live_hbond_op, data, ligand_coords, "hbond")
