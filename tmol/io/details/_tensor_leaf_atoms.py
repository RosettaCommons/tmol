"""Compile fixed leaf and terminal frames for live, single-pose coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy
import torch

from tmol.pose._pose_stack import PoseStack


def _fixed_context_frames(
    pose: PoseStack,
    missing: torch.Tensor,
    targets: torch.Tensor,
    *,
    allow_hydrogen_axes: bool = False,
) -> tuple:
    """Resolve anchored context atoms using ideal internal coordinates.

    Heavy-atom free rotations require the full live environment clash search
    and cannot be frozen in a plan. Hydrogen-only targets carry zero heavy-atom
    clash score and deterministically select their zero-offset ideal dihedral.
    """
    from ._build_missing_context import _BlockBuild, _geometry

    if not bool(targets.any()):
        return ()
    pbt = pose.packed_block_types
    atom_types = {at.name: at for at in pbt.chem_db.atom_types}
    types = pose.block_type_ind.cpu().numpy()
    offsets = pose.block_coord_offset.cpu().numpy()
    connections = pose.inter_residue_connections.cpu().numpy()
    ports = pbt.conn_atom.cpu().numpy()
    # _BlockBuild uses only the finite mask to choose its anchor references.
    anchors = numpy.zeros((missing.shape[1], 3), dtype=numpy.float64)
    anchors[missing[0].cpu().numpy()] = numpy.nan
    geometry = {
        b: _geometry(pbt.active_block_types[t], atom_types)
        for b, t in enumerate(types[0].tolist())
        if t >= 0
    }

    def resolve_global_ref(build, start: int, ref):
        if not isinstance(ref, tuple):
            return (
                int(build.node_global[ref])
                if ref in build.node_global
                else start + int(ref)
            )
        kind, origin, through = ref
        origin_global = (
            int(build.node_global[origin])
            if origin in build.node_global
            else start + int(origin)
        )
        through_global = (
            None
            if through is None
            else (
                int(build.node_global[through])
                if through in build.node_global
                else start + int(through)
            )
        )
        return (str(kind), origin_global, through_global)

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
            if not allow_hydrogen_axes and any(
                isinstance(ref, tuple) for ref in step.refs
            ):
                raise ValueError("Terminal atom has no fixed three-anchor frame")
            refs = tuple(resolve_global_ref(build, start, ref) for ref in step.refs)
            frames.append(
                (
                    start + int(step.atom),
                    refs,
                    float(step.dist),
                    float(step.theta),
                    float(step.phi),
                )
            )
    return tuple(frames)


def _resolve_context_ref(coords: torch.Tensor, ref) -> torch.Tensor:
    if not isinstance(ref, tuple):
        return coords[0, ref]
    kind, origin, through = ref
    o = coords[0, origin]
    if kind == "perp" and through is not None:
        axis = torch.nn.functional.normalize(coords[0, through] - o, dim=-1)
        other = torch.nn.functional.one_hot(torch.argmin(axis.abs()), 3).to(o.dtype)
        return o + torch.linalg.cross(axis, other)
    return o + o.new_tensor([1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0])


def _place_context_frames(coords: torch.Tensor, frames: tuple) -> None:
    from ._build_missing_context import _place_torch

    for atom, (a, b, c), distance, theta, phi in frames:
        coords[0, atom] = _place_torch(
            _resolve_context_ref(coords, a),
            _resolve_context_ref(coords, b),
            _resolve_context_ref(coords, c),
            distance,
            theta,
            phi,
        )


def _hydrogen_frames(
    pbt,
    leaf: torch.Tensor,
    offsets: torch.Tensor,
    types: torch.Tensor,
    connections: torch.Tensor,
) -> tuple:
    """Resolve local and connected heavy neighbours without retaining chemistry."""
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
        partners = connections[p[:, None], b[:, None], ann.par_conn[t, a].clamp_min(0)]
        block, port = partners.long().unbind(-1)
        other_type = bt[p[:, None], block.clamp_min(0)]
        atom = pbt.conn_atom[other_type, port.clamp_min(0)].long()
        valid = (
            (slots < ann.n_par_conn[t, a, None])
            & (block >= 0)
            & (port >= 0)
            & (atom >= 0)
        )
        offset = offsets[p[:, None], block.clamp_min(0)].long()
        neighbors.append((offset + atom.clamp_min(0), valid))
    return (
        p,
        start + a,
        start + ann.parent[t, a],
        ann.dist[t, a, None],
        tuple(neighbors),
    )


def _place_hydrogens(coords: torch.Tensor, frames: tuple) -> torch.Tensor:
    """Place H opposite their parent's heavy neighbors using current geometry."""
    if not frames:
        return coords
    pose, target, parent_index, distance, neighbors = frames
    parent = coords[pose, parent_index]

    def directions(indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        vectors = coords[pose[:, None], indices] - parent[:, None]
        vectors = torch.where(valid[..., None], vectors, torch.ones_like(vectors))
        unit = vectors / torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        return torch.where(valid[..., None], unit, 0).sum(dim=1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    result = coords.clone()
    result[pose, target] = parent - distance * acc / torch.linalg.vector_norm(
        acc, dim=-1, keepdim=True
    )
    return result


@dataclass(frozen=True)
class _TensorLeafPlan:
    """Rebuild a fixed inventory from ordered heavy atoms without reference xyz."""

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
        """Compile a single fully mapped pose with missing hydrogens and termini."""
        from ._build_missing_leaf_atoms import _setup_for_leaf_atom_coord_building
        from ._tensor_metal_atoms import _free_ion_frames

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
        targets = leaf.clone()
        terminal = ()
        context = torch.zeros_like(missing)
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
        # Remap only the type axis. Atom and connection indices stay local.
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
            *(table[used.long()] for table in tables),
            pose.coords.new_empty((0, 0)),
        )
        post_steps = []
        if pbt.has_conformer_frames and bool(
            (pbt.conformer_types[bt][..., None] & (missing & ~context)).any()
        ):
            from .compiled._compiled import _gen_pose_leaf_atoms

            sample_heavy = pose.coords[0, source]
            if not bool(torch.isfinite(sample_heavy).all()):
                sample_heavy = (
                    torch.arange(
                        source.numel() * 3, device=pose.device, dtype=torch.float32
                    )
                    .reshape(-1, 3)
                    .sin()
                )
            probe = pose.coords.new_full((*mask.shape, 3), float("nan"))
            probe[0, source] = sample_heavy
            _place_context_frames(probe, terminal)
            probe = _gen_pose_leaf_atoms(probe, *args)
            conformer_blocks = (blocks >= 0) & pbt.conformer_types[bt]
            rebuildable = pbt.conformer_atoms[bt]
            remaining = torch.zeros_like(missing)
            while True:
                missing_pose = torch.isnan(probe).any(dim=-1) & ~virtual
                remaining[real] = missing_pose.flatten()
                rem_targets = (
                    remaining & conformer_blocks.unsqueeze(-1) & real & rebuildable
                )
                if not bool(rem_targets.any()):
                    break
                next_probe = _gen_pose_leaf_atoms(
                    probe, rem_targets, missing_pose, *args[2:]
                )
                next_missing = torch.isnan(next_probe).any(dim=-1) & ~virtual
                if not torch.equal(next_missing, missing_pose):
                    post_steps.append(
                        ("icoor", (rem_targets.clone(), missing_pose.clone()))
                    )
                    probe = next_probe
                    continue
                if bool((rem_targets & ~hydrogen).any()):
                    raise ValueError("Missing atoms require additional live context")
                ctx_frames = _fixed_context_frames(
                    pose, missing_pose, rem_targets, allow_hydrogen_axes=True
                )
                if not ctx_frames:
                    raise ValueError("Missing atoms require additional live context")
                probe = next_probe.clone()
                _place_context_frames(probe, ctx_frames)
                if torch.equal(torch.isnan(probe).any(dim=-1) & ~virtual, missing_pose):
                    raise ValueError("Missing atoms require additional live context")
                post_steps.append(("context", ctx_frames))
            if bool((torch.isnan(probe).any(dim=-1) & ~virtual).any()):
                raise ValueError("Missing atoms require additional live context")
        return cls(
            source.clone(),
            args,
            terminal,
            frames,
            metal_frames,
            tuple(post_steps),
        )

    @torch.no_grad()
    def __call__(
        self, heavy: torch.Tensor, *, _check_finite: bool = True
    ) -> torch.Tensor:
        """Return freshly placed coordinates for fixed-H scoring."""
        from ._tensor_metal_atoms import _place_free_ions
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
        result = _place_hydrogens(built, self.hydrogen_frames)
        result = _place_free_ions(result, self.metal_frames)
        if _check_finite and not bool(torch.isfinite(result).all()):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return result
