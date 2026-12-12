"""Fixed free-ion topology with the native fit to live donor coordinates."""

from __future__ import annotations

import numpy
import torch


def _free_ion_frames(pose) -> tuple[tuple, torch.Tensor]:
    from tmol.database.chemical import _metal_table

    vertices = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    pbt = pose.packed_block_types
    types = pose.block_type_ind64[0].tolist()
    offsets = pose.block_coord_offset[0].tolist()
    connections = pose.inter_residue_connections[0].tolist()
    virtual = torch.zeros_like(pose.real_atoms)
    frames = []
    for block, type_index in enumerate(types):
        if type_index < 0:
            continue
        block_type = pbt.active_block_types[type_index]
        if not block_type.properties.virtual:
            continue
        if len(block_type.metal_sites) != 1:
            raise ValueError("Virtual atoms require unsupported live context")
        site = block_type.metal_sites[0]
        if (
            site.internal_satisfiers
            or set(block_type.properties.virtual) != set(site.site_virts)
            or {a.name for a in block_type.atoms} != {site.metal_atom, *site.site_virts}
        ):
            raise ValueError("Virtual atoms require unsupported live context")
        targets = tuple(
            offsets[block] + block_type.atom_to_idx[v] for v in site.site_virts
        )
        virtual[0, list(targets)] = True
        metal = offsets[block] + block_type.atom_to_idx[site.metal_atom]
        donors, filled = [], []
        for index, name in enumerate(site.site_connections):
            other, port = connections[block][block_type.connection_to_cidx[name]]
            if other < 0:
                continue
            partner = pbt.active_block_types[types[other]]
            donors.append(
                offsets[other] + partner.atom_to_idx[partner.connections[port].atom]
            )
            filled.append(index)
        distances = {ic.name: ic.d for ic in block_type.icoors}
        frames.append(
            (
                metal,
                targets,
                torch.tensor([metal, *donors], dtype=torch.long, device=pose.device),
                tuple(filled),
                tuple(tuple(v) for v in vertices[site.geometry]),
                tuple(float(distances[v]) for v in site.site_virts),
            )
        )
    return tuple(frames), virtual


def _place_free_ions(coords: torch.Tensor, frames: tuple) -> torch.Tensor:
    if not frames:
        return coords
    from ._metal_geometry import _best_rotation, _unit

    for metal, targets, anchors, filled, vertices, distances in frames:
        verts = numpy.asarray(vertices, dtype=numpy.float64)
        rotation = numpy.eye(3)
        if filled:
            # Keep the reference NumPy fit and float32 subtraction exactly.
            # Only live center/donor coordinates cross to the host; no pose or
            # chemistry object is rebuilt, and no prior orientation is reused.
            xyz = coords[0, anchors].detach().cpu().numpy()
            rotation = _best_rotation(
                _unit(xyz[1:] - xyz[0]), _unit(verts[list(filled)])
            )
        verts /= numpy.linalg.norm(verts, axis=1, keepdims=True)
        offsets = coords.new_tensor(
            (verts @ rotation.T)
            * numpy.asarray(distances, dtype=numpy.float64)[:, None]
        )
        coords[0, list(targets)] = coords[0, metal] + offsets
    return coords
