"""Assemble fixed-topology coordinates using the standalone CPU kernels."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from tmol_core._native import HostOp
from tmol_core.array import exclusive_cumsum
from tmol_core.chemical.packed import PackedBlockTypesData
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.io import canonical_build as build, missing_atoms
from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array
from tmol_core.io.canonical_ordering import (
    CanonicalOrdering,
    histidine_atom_indices,
    only_coordinates_a_metal,
)
from tmol_core.io.structure_io import atom_array_from_file
from tmol_core.pose.bond_separation import bond_separation_for_pbt


@dataclass(frozen=True)
class HostPose:
    coords: np.ndarray
    block_coord_offset: np.ndarray
    block_type_ind: np.ndarray
    inter_residue_connections: np.ndarray
    packed_block_types: PackedBlockTypesData

    def topology(self):
        from tmol_core.scoring.plan import PairTopology

        pbt, ids = self.packed_block_types, self.block_type_ind
        conns = self.inter_residue_connections
        near = bond_separation_for_pbt(pbt, ids, conns)
        poses, blocks = ids.shape
        first = np.arange(ids.size, dtype=np.int32).reshape(ids.shape)
        off = (
            self.block_coord_offset
            + np.arange(poses, dtype=np.int32)[:, None] * self.coords.shape[1]
        )
        return PairTopology(
            off.ravel(),
            first,
            ids,
            conns,
            first.ravel() % blocks,
            first.ravel() // blocks,
            near.near_blocks,
            near.bondsep,
            pbt.n_atoms,
        )


def _grow_palette(pbt, co, patches, metals):
    if patches or metals:
        raise NotImplementedError("native preparation requires a fixed residue palette")
    return pbt


def _complete(host, coords, pbt, types, offsets, conns, masks):
    missing = np.zeros((*types.shape, pbt.max_n_atoms), bool)
    flat = np.zeros(coords.shape[:2], bool)
    for p, row in enumerate(masks):
        for r, available in enumerate(row):
            start = offsets[p, r]
            missing[p, r, : len(available)] = flat[
                p, start : start + len(available)
            ] = ~available
    if not flat.any():
        return coords
    palette = pbt.active_block_types, pbt.atom_is_hydrogen, pbt.max_n_atoms
    info = missing_atoms.prepare_leaf_icoor_metadata(*palette)
    args = (
        coords,
        missing,
        flat,
        offsets,
        types,
        conns,
        pbt.n_atoms,
        pbt.atom_downstream_of_conn,
        info.anc_uaids,
        info.geom.astype(coords.dtype),
        info.anc_uaids_backup,
        info.geom_backup.astype(coords.dtype),
        np.empty((0, 0), coords.dtype),
    )
    coords = host.stage(HostOp.LEAF_ATOMS, args, np.empty_like(coords))
    h = missing_atoms.prepare_h_completion_metadata(*palette)
    if np.any(h.eligible[types] & missing):
        args = (
            coords,
            types,
            offsets,
            conns,
            pbt.conn_atom,
            missing,
            h.eligible,
            h.parent,
            h.neigh,
            h.n_neigh,
            h.dist.astype(coords.dtype),
            h.par_conn,
            h.n_par_conn,
        )
        coords = host.stage(HostOp.HYDROGEN, args, np.empty_like(coords))
    if not np.isfinite(coords).all():
        raise ValueError("could not reconstruct all missing atoms from the input")
    return coords


def prepare_pose(path, database, host):
    chem = database.chemical
    co = CanonicalOrdering.from_chemdb(chem)
    fields = prepare_canonical_atom_array(
        atom_array_from_file(path),
        co,
        chemical_database=chem,
        unknown_residues="raise",
        filter_missing_mainchain=False,
    ).fields
    residues = ResidueTypeSet.from_database(chem).residue_types
    pbt = PackedBlockTypesData.from_restypes(
        chem, [r for r in residues if not only_coordinates_a_metal(r)]
    )
    types = fields["res_types"].astype(np.int32)
    if not types.size or np.any(types < 0):
        raise ValueError("native preparation requires nonempty unpadded structures")
    xyz = fields["coords"]
    resolve = partial(
        build.resolve_input_variants,
        grow_palette=_grow_palette,
        resolve_histidine=partial(host.histidine, histidine_atom_indices(co.his_inds)),
    )
    ids, conns, xyz, present, pbt, _ = build.select_and_connect(
        co,
        pbt,
        fields,
        types,
        fields["chain_id"],
        xyz,
        np.isfinite(xyz).all(axis=-1),
        fields["res_not_connected"],
        resolve_variants=resolve,
    )
    prepared, _ = build._canonical_metadata(pbt, co)
    _, xyz, masks, _ = build.map_canonical_blocks(
        pbt,
        prepared,
        ids,
        types >= 0,
        xyz,
        present,
        fields.get("methyl_branch_is_equivalent"),
        allow_nonleaf=False,
    )
    offsets = exclusive_cumsum(pbt.n_atoms[ids])
    coords = _complete(host, np.stack(xyz), pbt, ids, offsets, conns, masks)
    return HostPose(coords, offsets, ids, conns, pbt)
