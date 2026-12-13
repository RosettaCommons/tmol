"""Fixed-topology leaf, hydrogen, and metal-virtual coordinate placement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy
import torch

from tmol.pose._pose_stack import PoseStack


def _free_ion_frames(pose: PoseStack) -> tuple[tuple, torch.Tensor]:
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
        bt = pbt.active_block_types[type_index]
        if not bt.properties.virtual:
            continue
        if len(bt.metal_sites) != 1:
            raise ValueError("Virtual atoms require unsupported live context")
        site = bt.metal_sites[0]
        if (
            site.internal_satisfiers
            or set(bt.properties.virtual) != set(site.site_virts)
            or {a.name for a in bt.atoms} != {site.metal_atom, *site.site_virts}
        ):
            raise ValueError("Virtual atoms require unsupported live context")
        targets = tuple(offsets[block] + bt.atom_to_idx[v] for v in site.site_virts)
        virtual[0, list(targets)] = True
        metal = offsets[block] + bt.atom_to_idx[site.metal_atom]
        donors, filled = [], []
        for idx, name in enumerate(site.site_connections):
            other, port = connections[block][bt.connection_to_cidx[name]]
            if other < 0:
                continue
            partner = pbt.active_block_types[types[other]]
            donors.append(
                offsets[other] + partner.atom_to_idx[partner.connections[port].atom]
            )
            filled.append(idx)
        dists = {ic.name: float(ic.d) for ic in bt.icoors}
        frames.append(
            (
                metal,
                targets,
                torch.tensor([metal, *donors], dtype=torch.long, device=pose.device),
                tuple(filled),
                tuple(tuple(v) for v in vertices[site.geometry]),
                tuple(dists[v] for v in site.site_virts),
            )
        )
    return tuple(frames), virtual


def _place_free_ions(coords: torch.Tensor, frames: tuple) -> torch.Tensor:
    if not frames:
        return coords
    from ._metal_geometry import _best_rotation, _unit

    for metal, targets, anchors, filled, vertices, distances in frames:
        verts = numpy.asarray(vertices, dtype=numpy.float64)
        rot = numpy.eye(3)
        if filled:
            xyz = coords[0, anchors].detach().cpu().numpy()
            rot = _best_rotation(_unit(xyz[1:] - xyz[0]), _unit(verts[list(filled)]))
        verts /= numpy.linalg.norm(verts, axis=1, keepdims=True)
        offsets = coords.new_tensor(
            (verts @ rot.T) * numpy.asarray(distances, dtype=numpy.float64)[:, None]
        )
        coords[0, list(targets)] = coords[0, metal] + offsets
    return coords


def _fixed_context_frames(
    pose: PoseStack,
    missing: torch.Tensor,
    targets: torch.Tensor,
    *,
    allow_hydrogen_axes: bool = False,
) -> tuple:
    from ._build_missing_context import _BlockBuild, _geometry

    if not bool(targets.any()):
        return ()
    pbt = pose.packed_block_types
    atom_types = {at.name: at for at in pbt.chem_db.atom_types}
    types = pose.block_type_ind.cpu().numpy()
    offsets = pose.block_coord_offset.cpu().numpy()
    connections = pose.inter_residue_connections.cpu().numpy()
    ports = pbt.conn_atom.cpu().numpy()
    anchors = numpy.zeros((missing.shape[1], 3), dtype=numpy.float64)
    anchors[missing[0].cpu().numpy()] = numpy.nan
    geometry = {
        b: _geometry(pbt.active_block_types[t], atom_types)
        for b, t in enumerate(types[0].tolist())
        if t >= 0
    }

    def resolve_ref(build, start: int, ref):
        if not isinstance(ref, tuple):
            return int(build.node_global.get(ref, start + int(ref)))
        kind, origin, through = ref
        og = int(build.node_global.get(origin, start + int(origin)))
        tg = (
            None
            if through is None
            else int(build.node_global.get(through, start + int(through)))
        )
        return (str(kind), og, tg)

    frames = []
    for block in torch.where(targets[0].any(-1))[0].tolist():
        indices = set(torch.where(targets[0, block])[0].tolist())
        start = int(offsets[0, block])
        build = _BlockBuild(
            0,
            block,
            start,
            geometry[block],
            indices,
            anchors,
            connections,
            ports,
            offsets,
            types,
            geometry,
        )
        if set(build.built) != indices or (build.axes and not allow_hydrogen_axes):
            raise ValueError("Terminal atoms require live context search")
        for step in build.steps:
            if not allow_hydrogen_axes and any(isinstance(r, tuple) for r in step.refs):
                raise ValueError("Terminal atom has no fixed three-anchor frame")
            frames.append(
                (
                    start + int(step.atom),
                    tuple(resolve_ref(build, start, r) for r in step.refs),
                    float(step.dist),
                    float(step.theta),
                    float(step.phi),
                )
            )
    return tuple(frames)


def _place_context_frames(coords: torch.Tensor, frames: tuple) -> None:
    if not frames:
        return
    from ._build_missing_context import _place_torch

    def ref_xyz(ref) -> torch.Tensor:
        if not isinstance(ref, tuple):
            return coords[0, ref]
        kind, origin, through = ref
        o = coords[0, origin]
        if kind == "perp" and through is not None:
            axis = torch.nn.functional.normalize(coords[0, through] - o, dim=-1)
            other = torch.nn.functional.one_hot(torch.argmin(axis.abs()), 3).to(o.dtype)
            return o + torch.linalg.cross(axis, other)
        return o + o.new_tensor([1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0])

    for atom, (a, b, c), dist, theta, phi in frames:
        coords[0, atom] = _place_torch(
            ref_xyz(a), ref_xyz(b), ref_xyz(c), dist, theta, phi
        )


def _hydrogen_frames(
    pbt,
    leaf: torch.Tensor,
    offsets: torch.Tensor,
    types: torch.Tensor,
    connections: torch.Tensor,
) -> tuple:
    ann = pbt.h_completion_ann
    bt = types.long().clamp_min(0)
    p, b, a = torch.where(ann.eligible[bt] & leaf & (types >= 0).unsqueeze(-1))
    if p.numel() == 0:
        return ()
    t = bt[p, b]
    start = offsets[p, b].long()
    slots = torch.arange(ann.neigh.shape[-1], device=types.device)
    neighbors = [
        (start[:, None] + ann.neigh[t, a].clamp_min(0), slots < ann.n_neigh[t, a, None])
    ]
    if connections.shape[2]:
        block, port = (
            connections[p[:, None], b[:, None], ann.par_conn[t, a].clamp_min(0)]
            .long()
            .unbind(-1)
        )
        atom = pbt.conn_atom[
            bt[p[:, None], block.clamp_min(0)], port.clamp_min(0)
        ].long()
        valid = (
            (slots < ann.n_par_conn[t, a, None])
            & (block >= 0)
            & (port >= 0)
            & (atom >= 0)
        )
        neighbors.append(
            (
                offsets[p[:, None], block.clamp_min(0)].long() + atom.clamp_min(0),
                valid,
            )
        )
    return (
        p,
        start + a,
        start + ann.parent[t, a],
        ann.dist[t, a, None],
        tuple(neighbors),
    )


def _place_hydrogens(coords: torch.Tensor, frames: tuple) -> torch.Tensor:
    if not frames:
        return coords
    pose, target, parent_idx, distance, neighbors = frames
    parent = coords[pose, parent_idx]

    def directions(indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        vec = coords[pose[:, None], indices] - parent[:, None]
        vec = torch.where(valid[..., None], vec, torch.ones_like(vec))
        unit = vec / torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        return torch.where(valid[..., None], unit, 0).sum(dim=1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    out = coords.clone()
    out[pose, target] = parent - distance * acc / torch.linalg.vector_norm(
        acc, dim=-1, keepdim=True
    )
    return out


@dataclass(frozen=True)
class _TensorLeafPlan:
    source: torch.Tensor
    leaf_args: tuple[torch.Tensor, ...]
    terminal_frames: tuple
    hydrogen_frames: tuple
    metal_frames: tuple = ()
    post_leaf_steps: tuple = ()

    @classmethod
    @torch.no_grad()
    def from_pose(  # noqa: C901
        cls, pose: PoseStack, source: torch.Tensor
    ) -> _TensorLeafPlan:
        from ._build_missing_leaf_atoms import _setup_for_leaf_atom_coord_building
        from .compiled._compiled import _gen_pose_leaf_atoms

        if pose.n_poses != 1 or not bool(pose.real_atoms.all()):
            raise ValueError("Leaf plans require one unpadded pose")
        if (
            source.dtype != torch.long
            or source.ndim != 1
            or source.device != pose.device
            or source.unique().numel() != source.numel()
            or bool(((source < 0) | (source >= pose.max_n_pose_atoms)).any())
        ):
            raise ValueError("Invalid heavy-atom mapping")
        pbt = pose.packed_block_types
        types = pose.block_type_ind64
        bt = types.clamp_min(0)
        atom = torch.arange(pbt.max_n_atoms, device=pose.device)
        real = (types >= 0)[..., None] & (atom < pbt.n_atoms[bt][..., None])
        packed_missing = torch.ones_like(pose.real_atoms)
        packed_missing[0, source] = False
        metal_frames, virtual = _free_ion_frames(pose)
        if bool(virtual[0, source].any()):
            raise ValueError("Source atoms must exclude virtual atoms")
        packed_missing &= ~virtual
        missing = torch.zeros_like(real)
        missing[real] = packed_missing.flatten()
        hydrogen = pbt.atom_is_hydrogen[bt].bool() & real
        if bool((hydrogen & ~missing).any()):
            raise ValueError("Source atoms must exclude hydrogens")
        _, packed_real, leaf, mask, offsets, blocks, conns, *_ = (
            _setup_for_leaf_atom_coord_building(
                pbt,
                types,
                real,
                pose.coords.new_empty((*real.shape, 3)),
                missing,
                pose.inter_residue_connections,
            )
        )
        if not torch.equal(packed_real, pose.real_atoms) or not torch.equal(
            offsets, pose.block_coord_offset
        ):
            raise ValueError("Leaf plan requires the original packed layout")
        targets, terminal, context = leaf.clone(), (), torch.zeros_like(missing)
        if pbt.has_conformer_frames:
            rebuild = (
                missing & pbt.conformer_types[bt][..., None] & pbt.conformer_atoms[bt]
            )
            context = rebuild & ~hydrogen
            terminal = _fixed_context_frames(pose, mask, context)
            mask[0] &= ~context[real]
            targets = (targets | rebuild) & ~context
        if not torch.equal(targets[real], mask.flatten()):
            raise ValueError("Missing atoms require additional live context")
        frames = _hydrogen_frames(pbt, leaf, offsets, blocks, conns)
        used, mapped = torch.unique(blocks[blocks >= 0], return_inverse=True)
        local = torch.full_like(blocks, -1)
        local[blocks >= 0] = mapped.int()
        ann = pbt.build_missing_leaf_atom_icoor_ann
        tables = (
            pbt.n_atoms,
            pbt.atom_downstream_of_conn,
            ann.anc_uaids,
            ann.geom,
            ann.anc_uaids_backup,
            ann.geom_backup,
        )
        args = (
            targets,
            mask,
            offsets,
            local,
            conns,
            *(t[used.long()] for t in tables),
            pose.coords.new_empty((0, 0)),
        )
        post_steps = []
        if pbt.has_conformer_frames and bool(
            (pbt.conformer_types[bt][..., None] & (missing & ~context)).any()
        ):
            sample = pose.coords[0, source]
            if not bool(torch.isfinite(sample).all()):
                sample = (
                    torch.arange(
                        source.numel() * 3, device=pose.device, dtype=torch.float32
                    )
                    .reshape(-1, 3)
                    .sin()
                )
            probe = pose.coords.new_full((*mask.shape, 3), float("nan"))
            probe[0, source] = sample
            _place_context_frames(probe, terminal)
            probe = _gen_pose_leaf_atoms(probe, *args)
            conf_mask = (
                ((blocks >= 0) & pbt.conformer_types[bt]).unsqueeze(-1)
                & real
                & pbt.conformer_atoms[bt]
            )
            rem = torch.zeros_like(missing)
            while True:
                missing_pose = torch.isnan(probe).any(dim=-1) & ~virtual
                rem[real] = missing_pose.flatten()
                rem_targets = rem & conf_mask
                if not bool(rem_targets.any()):
                    break
                nxt = _gen_pose_leaf_atoms(probe, rem_targets, missing_pose, *args[2:])
                if not torch.equal(
                    torch.isnan(nxt).any(dim=-1) & ~virtual, missing_pose
                ):
                    post_steps.append(
                        ("icoor", (rem_targets.clone(), missing_pose.clone()))
                    )
                    probe = nxt
                    continue
                if bool((rem_targets & ~hydrogen).any()):
                    raise ValueError("Missing atoms require additional live context")
                ctx = _fixed_context_frames(
                    pose, missing_pose, rem_targets, allow_hydrogen_axes=True
                )
                probe = nxt.clone()
                _place_context_frames(probe, ctx)
                if not ctx or torch.equal(
                    torch.isnan(probe).any(dim=-1) & ~virtual, missing_pose
                ):
                    raise ValueError("Missing atoms require additional live context")
                post_steps.append(("context", ctx))
            if bool((torch.isnan(probe).any(dim=-1) & ~virtual).any()):
                raise ValueError("Missing atoms require additional live context")
        return cls(
            source.clone(), args, terminal, frames, metal_frames, tuple(post_steps)
        )

    @torch.no_grad()
    def __call__(
        self, heavy: torch.Tensor, *, _check_finite: bool = True
    ) -> torch.Tensor:
        from .compiled._compiled import _gen_pose_leaf_atoms

        if (
            heavy.shape != (self.source.numel(), 3)
            or heavy.dtype != torch.float32
            or heavy.device != self.source.device
        ):
            raise ValueError("Heavy coordinates differ from the prepared layout")
        coords = heavy.new_full((*self.leaf_args[1].shape, 3), float("nan"))
        coords[0, self.source] = heavy
        _place_context_frames(coords, self.terminal_frames)
        built = _gen_pose_leaf_atoms(coords, *self.leaf_args)
        for kind, payload in self.post_leaf_steps:
            if kind == "icoor":
                built = _gen_pose_leaf_atoms(
                    built, payload[0], payload[1], *self.leaf_args[2:]
                )
            else:
                _place_context_frames(built, payload)
        result = _place_free_ions(
            _place_hydrogens(built, self.hydrogen_frames), self.metal_frames
        )
        if _check_finite and not bool(torch.isfinite(result).all()):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return result
