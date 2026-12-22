"""Framework-neutral fixed-topology leaf, hydrogen, and metal-virtual planning."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from tmol_core.chemical import _is_metal_cluster, _metal_table
from tmol_core.runtime import Array, to_numpy
from tmol_core.io.context import _BlockBuild, _geometry, context_frame_xyz
from tmol_core.io.metal_detection import _metal_rotation
from tmol_core.io.metal_geometry import _best_rotation, _unit
from tmol_core.io.missing_atoms import (
    prepare_h_completion_metadata,
    prepare_leaf_atom_flags,
    prepare_leaf_icoor_metadata,
)


def _metal_frames_numpy(pose, types, offsets, conns):
    """Build metal frames from the host arrays already used by the leaf plan."""
    vertices = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    pbt = pose.packed_block_types
    virtual = np.zeros(pose.coords.shape[:2], dtype=bool)
    anchors, centers, targets, sites = [], [], [], []
    for block, tidx in enumerate(types):
        if tidx < 0 or not (bt := pbt.active_block_types[tidx]).properties.virtual:
            continue
        if set(bt.properties.virtual) != {
            v for site in bt.metal_sites for v in site.site_virts
        }:
            raise ValueError("Virtual atoms require unsupported live context")
        offset = int(offsets[block])
        for site in bt.metal_sites:
            if not site.site_virts:
                continue
            atoms = [offset + bt.atom_to_idx[v] for v in site.site_virts]
            names = (site.metal_atom, *site.internal_satisfiers)
            frame = [offset + bt.atom_to_idx[name] for name in names]
            filled = []
            for idx, name in enumerate(site.site_connections):
                other, port = conns[block, bt.connection_to_cidx[name]]
                if other >= 0:
                    partner = pbt.active_block_types[types[other]]
                    atom = partner.connections[port].atom
                    frame.append(offsets[other] + partner.atom_to_idx[atom])
                    filled.append(idx)
            if _is_metal_cluster(bt):
                verts = [
                    bt.ideal_coords[bt.icoors_index[n]]
                    for n in (*names, *site.site_virts)
                ]
                distances = None
                # Without internal anchors the fit aligns its first donor exactly.
                # Recover that choice from the pose, independent of port order.
                if len(names) == 1 and len(filled) > 1:
                    xyz = to_numpy(pose.coords)[0]
                    rays = _unit(xyz[atoms] - xyz[frame[0]])
                    donors = _unit(xyz[frame[1:]] - xyz[frame[0]])
                    first = int(np.argmax((rays[filled] * donors).sum(axis=1)))
                    frame[1], frame[first + 1] = frame[first + 1], frame[1]
                    filled[0], filled[first] = filled[first], filled[0]
            else:
                verts = vertices[site.geometry]
                distances = tuple(
                    float(bt.icoors[bt.icoors_index[v]].d) for v in site.site_virts
                )
            anchors.extend(frame)
            targets.extend(atoms)
            centers.extend([frame[0]] * len(atoms))
            sites.append(
                (
                    len(frame),
                    tuple(filled),
                    tuple(tuple(map(float, v)) for v in verts),
                    distances,
                )
            )

    if not sites:
        return (), virtual
    virtual[0, targets] = True
    indices = tuple(
        np.asarray(ids, dtype=np.int64) for ids in (anchors, centers, targets)
    )
    return (*indices, tuple(sites)), virtual


def _fixed_context_frames_numpy(
    pbt: Any,
    types: np.ndarray,
    offsets: np.ndarray,
    conns: np.ndarray,
    missing_packed: np.ndarray,
    targets: np.ndarray,
    *,
    allow_hydrogen_axes: bool = False,
) -> tuple[Any, ...]:
    if not bool(targets.any()):
        return ()
    atom_types = {at.name: at for at in pbt.chem_db.atom_types}
    ports = np.asarray(pbt._ensure_host_data().conn_atom, dtype=np.int32)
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
    bt = np.maximum(types, 0)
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
    # Match native completion. Only override H with two or more resolved neighbors.
    keep = sum(valid.sum(axis=1) for _, valid in neighbors) >= 2
    if not keep.any():
        return ()
    if not keep.all():
        p, a, t, start = p[keep], a[keep], t[keep], start[keep]
        neighbors = [(idx[keep], valid[keep]) for idx, valid in neighbors]
    return (
        p.astype(np.int64),
        (start + a).astype(np.int64),
        (start + h_ann.parent[t, a]).astype(np.int64),
        h_ann.dist[t, a, None].astype(np.float32),
        tuple(neighbors),
    )


def place_context_frames(coords, frames, xp, *, in_place=True):
    """Replay the same frames in the host probe, Torch and JAX."""
    for atom, refs, dist, theta, phi in frames:
        xyz = context_frame_xyz(coords[0], refs, dist, theta, phi, xp)
        if in_place:
            coords[0, atom] = xyz
        else:
            coords = coords.at[0, atom].set(xyz)
    return coords


def hydrogen_positions(coords, frames, xp, *, sqrt=None):
    """Place lone hydrogens opposite their parents' bonded neighbors."""
    pose, target, parent_idx, distance, neighbors = frames
    parent = coords[pose, parent_idx]

    # Match the XYZ reduction order across backends. Even one ULP in the norm
    # can change a distant hydrogen's rounded position and its neighbors' forces.
    sqrt = xp.sqrt if sqrt is None else sqrt

    def norm(v):
        squares = v * v
        return sqrt(squares[..., :1] + squares[..., 1:2] + squares[..., 2:3])

    def directions(indices, valid):
        vec = coords[pose[:, None], indices] - parent[:, None]
        vec = xp.where(valid[..., None], vec, 1.0)
        return xp.where(valid[..., None], vec / norm(vec), 0.0).sum(1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    return pose, target, parent - distance * acc / norm(acc)


def metal_displacements_numpy(
    anchors: np.ndarray, sites: tuple[Any, ...]
) -> np.ndarray:
    """Refit all sites on the host with a single gather and scatter per pose."""
    out = []
    anchors = np.asarray(anchors, dtype=np.float64)
    for size, filled, vertices, distances in sites:
        xyz, anchors = anchors[:size], anchors[size:]
        verts = np.asarray(vertices, dtype=np.float64)
        if distances is None:
            n = len(xyz) - len(filled)
            rot = _metal_rotation(verts, xyz[:n], xyz[n:], filled)
            if rot is None:
                raise ValueError("Unresolved metal cluster anchors")
            disp = (verts[n:] - verts[0]) @ rot
        else:
            rot = np.eye(3)
            if filled:
                rot = _best_rotation(
                    _unit(xyz[1:] - xyz[0]), _unit(verts[list(filled)])
                )
            disp = (_unit(verts) @ rot.T) * np.asarray(distances)[:, None]
            disp = disp.astype(np.float32)
        out.append(disp)
    return np.concatenate(out)


def prepare_tensor_leaf_plan_numpy(
    pose: Any,
    source: Array | None,
    *,
    run_leaf_probe: Callable[[np.ndarray, tuple[np.ndarray, ...]], np.ndarray],
) -> tuple[dict[str, Any], np.ndarray]:
    """Build leaf frames and packed hydrogen indices from one unpadded layout."""
    if pose.n_poses != 1:
        raise ValueError(
            "EnergyTensorPlan requires a singleton PoseStack (n_poses == 1)"
        )
    real_atoms = to_numpy(pose.real_atoms, dtype=bool)
    if not real_atoms.all():
        raise ValueError("Leaf plans require one unpadded pose")

    pbt = pose.packed_block_types
    host = pbt._ensure_host_data()
    types = to_numpy(pose.block_type_ind, dtype=np.int32)
    offsets = to_numpy(pose.block_coord_offset, dtype=np.int32)
    conns = to_numpy(pose.inter_residue_connections, dtype=np.int32)
    metal_frames, virtual = _metal_frames_numpy(pose, types[0], offsets[0], conns[0])
    bt = np.maximum(types, 0)
    grid = np.arange(pbt.max_n_atoms)[None, None, :]
    real = (types >= 0)[..., None] & (grid < host.n_atoms[bt][..., None])
    hydrogen = host.atom_is_hydrogen[bt].astype(bool) & real
    packed_hydrogen = hydrogen[real]
    if source is None:
        src = np.flatnonzero(~(packed_hydrogen | virtual[0]))
    else:
        src = to_numpy(source)
        if (
            src.dtype.kind not in "iu"
            or src.ndim != 1
            or np.unique(src).size != src.size
            or ((src < 0) | (src >= pose.max_n_pose_atoms)).any()
        ):
            raise ValueError(
                "Invalid heavy-atom mapping: expected a 1D array of unique "
                f"integer indices in [0, {pose.max_n_pose_atoms})"
            )
        src = src.astype(np.int64, copy=False)
        if virtual[0, src].any():
            raise ValueError("Source atoms must exclude virtual atoms")
        if packed_hydrogen[src].any():
            raise ValueError("Source atoms must exclude hydrogens")

    mask = ~virtual
    mask[0, src] = False
    missing = np.zeros_like(real)
    missing[real] = mask[0]
    inputs = (pbt.active_block_types, host.atom_is_hydrogen, pbt.max_n_atoms)
    meta = prepare_leaf_atom_flags(*inputs)
    is_leaf_bt = meta.is_leaf_atom[bt] & real
    sib_bt = meta.terminal_chi_sibling[bt]
    has_sib = (sib_bt >= 0) & real
    sib_clamp = np.maximum(sib_bt, 0)
    sib_present = ~np.take_along_axis(missing, sib_clamp, axis=-1)
    leaf = (is_leaf_bt | (has_sib & sib_present)) & missing

    targets = leaf
    terminal: tuple[Any, ...] = ()
    context = np.zeros_like(missing)
    if meta.has_conformer_frames and meta.conformer_atoms is not None:
        rebuild = (
            missing & meta.conformer_types[bt][..., None] & meta.conformer_atoms[bt]
        )
        context = rebuild & ~hydrogen
        terminal = _fixed_context_frames_numpy(
            pbt, types, offsets, conns, mask, context
        )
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
        offsets.copy(),
        local,
        conns.copy(),
        *(t[used] for t in tables),
        np.empty((0, 0), dtype=np.float32),
    )

    post_steps: list[tuple[str, Any]] = []
    if (
        meta.has_conformer_frames
        and meta.conformer_atoms is not None
        and bool((meta.conformer_types[bt][..., None] & (missing & ~context)).any())
    ):
        pose_coords = to_numpy(pose.coords, dtype=np.float32)
        sample = pose_coords[0, src]
        if not bool(np.isfinite(sample).all()):
            sample = np.sin(np.arange(src.size * 3, dtype=np.float32).reshape(-1, 3))
        probe = np.full((*mask.shape, 3), np.nan, dtype=np.float32)
        probe[0, src] = sample
        place_context_frames(probe, terminal, np)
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
                pbt,
                types,
                offsets,
                conns,
                missing_pose,
                rem_targets,
                allow_hydrogen_axes=True,
            )
            probe = nxt.copy()
            place_context_frames(probe, ctx, np)
            if not ctx or np.array_equal(
                np.isnan(probe).any(axis=-1) & ~virtual, missing_pose
            ):
                raise ValueError("Missing atoms require additional live context")
            post_steps.append(("context", ctx))
        if bool((np.isnan(probe).any(axis=-1) & ~virtual).any()):
            raise ValueError("Missing atoms require additional live context")

    plan = {
        "source": src.copy(),
        "leaf_args": args,
        "terminal_frames": terminal,
        "hydrogen_frames": h_frames,
        "metal_frames": metal_frames,
        "post_leaf_steps": tuple(post_steps),
    }
    return plan, np.flatnonzero(packed_hydrogen)
