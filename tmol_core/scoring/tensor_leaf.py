"""Framework-neutral fixed-topology leaf, hydrogen, and metal-virtual planning."""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Any

import numpy as np

from tmol_core.chemical import _metal_table
from tmol_core.io.context import _BlockBuild, _geometry
from tmol_core.io.metal_geometry import _best_rotation, _unit
from tmol_core.io.missing_atoms import (
    prepare_h_completion_metadata,
    prepare_leaf_atom_flags,
    prepare_leaf_icoor_metadata,
)


def _np(x: Any, dtype: Any = None) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype) if dtype is not None else np.asarray(x)


def pose_atom_masks_numpy(pose_stack: Any) -> tuple[np.ndarray, np.ndarray]:
    if int(pose_stack.coords.shape[0]) != 1:
        raise ValueError(
            "EnergyTensorPlan requires a singleton PoseStack (n_poses == 1)"
        )
    pbt = pose_stack.packed_block_types
    host = pbt._ensure_host_data()
    types = _np(pose_stack.block_type_ind, dtype=np.int64)
    bt = np.maximum(types, 0)
    grid = np.arange(pbt.max_n_atoms, dtype=np.int64)[None, None, :]
    real = (types >= 0)[..., None] & (grid < host.n_atoms[bt][..., None])
    is_h = host.atom_is_hydrogen[bt].astype(bool) & real
    return real, is_h


def default_physical_heavy_indices_numpy(pose_stack: Any) -> np.ndarray:
    real, is_h = pose_atom_masks_numpy(pose_stack)
    pbt = pose_stack.packed_block_types
    types = _np(pose_stack.block_type_ind, dtype=np.int64)
    virt = np.zeros_like(real)
    for b_idx, t_idx in enumerate(types[0].tolist()):
        if t_idx >= 0:
            bt = pbt.active_block_types[t_idx]
            for vname in bt.properties.virtual:
                virt[0, b_idx, bt.atom_to_idx[vname]] = True
    real_packed = _np(pose_stack.real_atoms, dtype=bool)[0]
    return np.flatnonzero(real_packed)[~(is_h | virt)[real]].astype(np.int64)


def _free_ion_frames_numpy(pose: Any) -> tuple[tuple[Any, ...], np.ndarray]:
    vertices = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    pbt = pose.packed_block_types
    raw_types = getattr(pose, "block_type_ind", getattr(pose, "block_type_ind64"))
    types = _np(raw_types, dtype=np.int64)[0].tolist()
    offsets = _np(pose.block_coord_offset, dtype=np.int64)[0].tolist()
    conns = _np(pose.inter_residue_connections, dtype=np.int64)[0].tolist()
    virtual = np.zeros(_np(pose.real_atoms).shape, dtype=bool)
    frames = []
    for block, tidx in enumerate(types):
        if tidx < 0 or not (bt := pbt.active_block_types[tidx]).properties.virtual:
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
        targets = tuple(
            int(offsets[block] + bt.atom_to_idx[v]) for v in site.site_virts
        )
        virtual[0, list(targets)] = True
        metal = int(offsets[block] + bt.atom_to_idx[site.metal_atom])
        donors, filled = [], []
        for idx, name in enumerate(site.site_connections):
            other, port = conns[block][bt.connection_to_cidx[name]]
            if other >= 0:
                partner = pbt.active_block_types[types[other]]
                donors.append(
                    int(
                        offsets[other]
                        + partner.atom_to_idx[partner.connections[port].atom]
                    )
                )
                filled.append(int(idx))
        dists = {ic.name: float(ic.d) for ic in bt.icoors}
        anchors = np.asarray([metal, *donors], dtype=np.int64)
        verts = tuple(tuple(float(x) for x in v) for v in vertices[site.geometry])
        frames.append(
            (
                metal,
                targets,
                anchors,
                tuple(filled),
                verts,
                tuple(dists[v] for v in site.site_virts),
            )
        )
    return tuple(frames), virtual


def _fixed_context_frames_numpy(
    pose: Any,
    missing_packed: np.ndarray,
    targets: np.ndarray,
    *,
    allow_hydrogen_axes: bool = False,
) -> tuple[Any, ...]:
    if not bool(targets.any()):
        return ()
    pbt = pose.packed_block_types
    host = pbt._ensure_host_data()
    atom_types = {at.name: at for at in pbt.chem_db.atom_types}
    types = _np(pose.block_type_ind, dtype=np.int32)
    offsets = _np(pose.block_coord_offset, dtype=np.int32)
    conns = _np(pose.inter_residue_connections, dtype=np.int32)
    ports = _np(host.conn_atom, dtype=np.int32)
    anchors = np.zeros((missing_packed.shape[1], 3), dtype=np.float64)
    anchors[missing_packed[0]] = np.nan
    geom = {
        b: _geometry(pbt.active_block_types[t], atom_types)
        for b, t in enumerate(types[0].tolist())
        if t >= 0
    }

    def resolve_ref(build: Any, start: int, ref: Any) -> Any:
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
    for block in np.flatnonzero(targets[0].any(axis=-1)).tolist():
        indices = set(np.flatnonzero(targets[0, block]).tolist())
        start = int(offsets[0, block])
        build = _BlockBuild(
            0,
            block,
            start,
            geom[block],
            indices,
            anchors,
            conns,
            ports,
            offsets,
            types,
            geom,
        )
        if set(build.built) != indices or (build.axes and not allow_hydrogen_axes):
            raise ValueError("Terminal atoms require live context search")
        for step in build.steps:
            if not allow_hydrogen_axes and any(isinstance(r, tuple) for r in step.refs):
                raise ValueError("Terminal atom has no fixed three-anchor frame")
            refs = tuple(resolve_ref(build, start, r) for r in step.refs)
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


def _hydrogen_frames_numpy(
    host_pbt: Any,
    h_ann: Any,
    leaf: np.ndarray,
    offsets: np.ndarray,
    types: np.ndarray,
    conns: np.ndarray,
) -> tuple[Any, ...]:
    bt = np.maximum(types.astype(np.int64), 0)
    p, b, a = np.where(h_ann.eligible[bt] & leaf & (types >= 0)[..., None])
    if p.size == 0:
        return ()
    t = bt[p, b]
    start = offsets[p, b].astype(np.int64)
    slots = np.arange(h_ann.neigh.shape[-1], dtype=np.int64)
    neighbors: list[tuple[np.ndarray, np.ndarray]] = [
        (
            start[:, None] + np.maximum(h_ann.neigh[t, a], 0),
            slots < h_ann.n_neigh[t, a, None],
        )
    ]
    if conns.shape[2]:
        pc = np.maximum(h_ann.par_conn[t, a], 0)
        rc = conns[p[:, None], b[:, None], pc].astype(np.int64)
        blk, port = rc[..., 0], rc[..., 1]
        atom = host_pbt.conn_atom[
            bt[p[:, None], np.maximum(blk, 0)], np.maximum(port, 0)
        ].astype(np.int64)
        valid = (
            (slots < h_ann.n_par_conn[t, a, None])
            & (blk >= 0)
            & (port >= 0)
            & (atom >= 0)
        )
        neighbors.append(
            (
                offsets[p[:, None], np.maximum(blk, 0)].astype(np.int64)
                + np.maximum(atom, 0),
                valid,
            )
        )
    return (
        p.astype(np.int64),
        (start + a).astype(np.int64),
        (start + h_ann.parent[t, a]).astype(np.int64),
        h_ann.dist[t, a, None].astype(np.float32),
        tuple(neighbors),
    )


def _hydrogen_positions(coords, frames, xp, *, sqrt=None):
    """Use the same float32 XYZ reduction order in both tensor frontends.

    Library norms can differ by one ULP. Rounding a placed H at a large
    coordinate can then measurably change the gradient on its neighbors.
    """
    pose, target, parent_idx, distance, neighbors = frames
    parent = coords[pose, parent_idx]

    sqrt = xp.sqrt if sqrt is None else sqrt

    def length(v):
        squares = v * v
        return sqrt(squares[..., :1] + squares[..., 1:2] + squares[..., 2:3])

    def directions(indices, valid):
        vec = coords[pose[:, None], indices] - parent[:, None]
        vec = xp.where(valid[..., None], vec, xp.ones_like(vec))
        unit = vec / length(vec)
        return xp.where(valid[..., None], unit, 0.0).sum(axis=1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    return parent - distance * acc / length(acc)


def place_context_frames_numpy(coords: np.ndarray, frames: tuple[Any, ...]) -> None:
    if not frames:
        return

    def ref_xyz(ref: Any) -> np.ndarray:
        if not isinstance(ref, tuple):
            return coords[0, ref]
        kind, origin, through = ref
        o = coords[0, origin]
        if kind == "perp" and through is not None:
            diff = coords[0, through] - o
            axis = diff / max(float(np.linalg.norm(diff)), 1e-12)
            other = np.zeros(3, dtype=o.dtype)
            other[int(np.argmin(np.abs(axis)))] = 1.0
            return o + np.cross(axis, other)
        return o + np.asarray(
            [1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0], dtype=o.dtype
        )

    for atom, (a, b, c), dist, theta, phi in frames:
        pa, pb, pc = ref_xyz(a), ref_xyz(b), ref_xyz(c)
        bc = pc - pb
        bc = bc / max(float(np.linalg.norm(bc)), 1e-12)
        n = np.cross(pb - pa, bc)
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        m = np.cross(n, bc)
        coords[0, atom] = pc + dist * (
            -math.cos(theta) * bc
            + math.sin(theta) * math.cos(phi) * m
            + math.sin(theta) * math.sin(phi) * n
        )


def compute_free_ion_displacements_numpy(
    anchor_xyz: list[np.ndarray], frames: tuple[Any, ...]
) -> list[tuple[int, tuple[int, ...], np.ndarray]]:
    out = []
    for xyz, (metal, targets, _anchors, filled, vertices, distances) in zip(
        anchor_xyz, frames, strict=True
    ):
        verts = np.asarray(vertices, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        if filled:
            rot = _best_rotation(_unit(xyz[1:] - xyz[0]), _unit(verts[list(filled)]))
        verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)
        disp = (verts @ rot.T) * np.asarray(distances, dtype=np.float64)[:, None]
        out.append((metal, targets, disp.astype(np.float32)))
    return out


def prepare_tensor_leaf_plan_numpy(
    pose: Any,
    source: np.ndarray,
    *,
    run_leaf_probe: Callable[[np.ndarray, tuple[np.ndarray, ...]], np.ndarray],
) -> dict[str, Any]:
    real_atoms = _np(pose.real_atoms, dtype=bool)
    if pose.n_poses != 1 or not bool(real_atoms.all()):
        raise ValueError("Leaf plans require one unpadded pose")
    src = _np(source)
    if (
        src.dtype != np.int64
        or src.ndim != 1
        or np.unique(src).size != src.size
        or bool(((src < 0) | (src >= pose.max_n_pose_atoms)).any())
    ):
        raise ValueError("Invalid heavy-atom mapping")

    pbt = pose.packed_block_types
    host = pbt._ensure_host_data()
    types = _np(pose.block_type_ind, dtype=np.int32)
    types64 = types.astype(np.int64)
    bt = np.maximum(types64, 0)
    offsets = _np(pose.block_coord_offset, dtype=np.int32)
    conns = _np(pose.inter_residue_connections, dtype=np.int32)

    grid = np.arange(pbt.max_n_atoms, dtype=np.int64)[None, None, :]
    real = (types64 >= 0)[..., None] & (grid < host.n_atoms[bt][..., None])
    packed_missing = np.ones_like(real_atoms)
    packed_missing[0, src] = False
    metal_frames, virtual = _free_ion_frames_numpy(pose)
    if bool(virtual[0, src].any()):
        raise ValueError("Source atoms must exclude virtual atoms")
    packed_missing &= ~virtual
    missing = np.zeros_like(real)
    missing[real] = packed_missing.reshape(-1)
    hydrogen = host.atom_is_hydrogen[bt].astype(bool) & real
    if bool((hydrogen & ~missing).any()):
        raise ValueError("Source atoms must exclude hydrogens")

    inputs = (pbt.active_block_types, host.atom_is_hydrogen, pbt.max_n_atoms)
    meta = prepare_leaf_atom_flags(*inputs)
    is_leaf_bt = meta.is_leaf_atom[bt] & real
    sib_bt = meta.terminal_chi_sibling[bt]
    has_sib = (sib_bt >= 0) & real
    sib_clamp = np.maximum(sib_bt, 0)
    sib_present = ~np.take_along_axis(missing, sib_clamp, axis=-1)
    leaf = (is_leaf_bt | (has_sib & sib_present)) & missing
    mask = packed_missing.copy()

    targets = leaf.copy()
    terminal: tuple[Any, ...] = ()
    context = np.zeros_like(missing)
    if meta.has_conformer_frames and meta.conformer_atoms is not None:
        rebuild = (
            missing & meta.conformer_types[bt][..., None] & meta.conformer_atoms[bt]
        )
        context = rebuild & ~hydrogen
        terminal = _fixed_context_frames_numpy(pose, mask, context)
        mask[0] &= ~context[real]
        targets = (targets | rebuild) & ~context
    if not np.array_equal(targets[real], mask.reshape(-1)):
        raise ValueError("Missing atoms require additional live context")

    h_frames = _hydrogen_frames_numpy(
        host, prepare_h_completion_metadata(*inputs), leaf, offsets, types, conns
    )
    used, mapped = np.unique(types[types >= 0], return_inverse=True)
    local = np.full_like(types, -1)
    local[types >= 0] = mapped.astype(np.int32)
    ann = prepare_leaf_icoor_metadata(*inputs)
    tables = (
        np.asarray(host.n_atoms, dtype=np.int32),
        np.asarray(host.atom_downstream_of_conn, dtype=np.int32),
        np.asarray(ann.anc_uaids, dtype=np.int32),
        np.asarray(ann.geom, dtype=np.float32),
        np.asarray(ann.anc_uaids_backup, dtype=np.int32),
        np.asarray(ann.geom_backup, dtype=np.float32),
    )
    args = (
        targets,
        mask,
        offsets,
        local,
        conns,
        *(t[used] for t in tables),
        np.empty((0, 0), dtype=np.float32),
    )

    post_steps: list[tuple[str, Any]] = []
    if (
        meta.has_conformer_frames
        and meta.conformer_atoms is not None
        and bool((meta.conformer_types[bt][..., None] & (missing & ~context)).any())
    ):
        pose_coords = _np(pose.coords, dtype=np.float32)
        sample = pose_coords[0, src]
        if not bool(np.isfinite(sample).all()):
            sample = np.sin(np.arange(src.size * 3, dtype=np.float32).reshape(-1, 3))
        probe = np.full((*mask.shape, 3), np.nan, dtype=np.float32)
        probe[0, src] = sample
        place_context_frames_numpy(probe, terminal)
        probe = run_leaf_probe(probe, args)
        conf_mask = (
            ((types >= 0) & meta.conformer_types[bt])[..., None]
            & real
            & meta.conformer_atoms[bt]
        )
        rem = np.zeros_like(missing)
        while True:
            missing_pose = np.isnan(probe).any(axis=-1) & ~virtual
            rem[real] = missing_pose.reshape(-1)
            rem_targets = rem & conf_mask
            if not bool(rem_targets.any()):
                break
            nxt = run_leaf_probe(probe, (rem_targets, missing_pose, *args[2:]))
            if not np.array_equal(np.isnan(nxt).any(axis=-1) & ~virtual, missing_pose):
                post_steps.append(("icoor", (rem_targets.copy(), missing_pose.copy())))
                probe = nxt
                continue
            if bool((rem_targets & ~hydrogen).any()):
                raise ValueError("Missing atoms require additional live context")
            ctx = _fixed_context_frames_numpy(
                pose, missing_pose, rem_targets, allow_hydrogen_axes=True
            )
            probe = nxt.copy()
            place_context_frames_numpy(probe, ctx)
            if not ctx or np.array_equal(
                np.isnan(probe).any(axis=-1) & ~virtual, missing_pose
            ):
                raise ValueError("Missing atoms require additional live context")
            post_steps.append(("context", ctx))
        if bool((np.isnan(probe).any(axis=-1) & ~virtual).any()):
            raise ValueError("Missing atoms require additional live context")

    return {
        "source": src.copy(),
        "leaf_args": args,
        "terminal_frames": terminal,
        "hydrogen_frames": h_frames,
        "metal_frames": metal_frames,
        "post_leaf_steps": tuple(post_steps),
    }
