"""Framework-independent helpers for differentiable hydrogen optimization."""

from __future__ import annotations

import numpy as np

from tmol_core.geometry import numpy_coord_dihedrals

# A hydrogen farther than this from its input position was placed by optH;
# refolding the unchanged atoms moves them by orders of magnitude less.
MOVED_TOLERANCE = 1e-3

# Stop after two consecutive steps that each improve the score by less than 0.05.
PROTON_CHI_MIN_OPTIONS = {"atol": 0.05, "patience": 2}


def proton_chi_torsion_mask(active_block_types, max_n_torsions: int) -> np.ndarray:
    """Return ``[n_types, max_n_torsions]`` bool mask of proton-chi torsions."""
    table = np.zeros((len(active_block_types), max_n_torsions), dtype=bool)
    for i, bt in enumerate(active_block_types):
        index = {torsion.name: j for j, torsion in enumerate(bt.torsions)}
        for sample in bt.chi_samples:
            if sample.is_proton and sample.chi_dihedral in index:
                table[i, index[sample.chi_dihedral]] = True
    return table


def _host_array(value) -> np.ndarray:
    return (
        value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    )


def _pdb_block_label(pdb_info, pi: int, bi: int) -> str:
    if pdb_info is None or pdb_info.residue_labels is None:
        return ""
    return (
        f" chain={pdb_info.chain_labels[pi][bi]}"
        f" resid={pdb_info.residue_labels[pi][bi]}"
    )


def format_missing_block_atoms(
    active_block_types,
    block_type_ind: np.ndarray,
    block_coord_offset: np.ndarray,
    coords: np.ndarray,
    block_has_missing_atoms: np.ndarray,
    *,
    pdb_info=None,
    skip_polymer: bool = False,
) -> list[str]:
    """Describe flagged blocks and their NaN atom names."""
    bad = []
    for pi, bi in zip(*np.nonzero(block_has_missing_atoms)):
        pi, bi = int(pi), int(bi)
        bt_ind = int(block_type_ind[pi, bi])
        if bt_ind < 0:
            continue
        bt = active_block_types[bt_ind]
        if skip_polymer and bt.properties.polymer.is_polymer:
            continue
        start = int(block_coord_offset[pi, bi])
        missing = np.isnan(coords[pi, start : start + len(bt.atoms)]).any(axis=-1)
        names = [bt.atoms[a].name for a in np.flatnonzero(missing).tolist()]
        label = _pdb_block_label(pdb_info, pi, bi)
        bad.append(f"pose={pi} block={bi} bt={bt.name}{label} missing_atoms={names}")
    return bad


def format_missing_heavy_atoms_error(
    active_block_types,
    block_type_ind: np.ndarray,
    block_coord_offset: np.ndarray,
    coords: np.ndarray,
    block_has_missing_atoms: np.ndarray,
    pdb_info=None,
) -> str:
    """Format the shared error when backprop_compatible_rebuild sees missing heavies."""
    bad = format_missing_block_atoms(
        active_block_types,
        block_type_ind,
        block_coord_offset,
        coords,
        block_has_missing_atoms,
        pdb_info=pdb_info,
    )
    return (
        "backprop_compatible_rebuild=True, but block(s) are missing heavy atoms. "
        "Only rotamer packing can build them, and packed coordinates carry no "
        "gradient. Supply the missing atoms, or pass "
        "backprop_compatible_rebuild=False to build them without gradients:\n  "
        + "\n  ".join(bad[:20])
    )


def format_missing_heavy_atoms_for_pose(pose, block_has_missing_atoms) -> str:
    """Format missing-heavy-atom diagnostics for a Torch or JAX PoseStack."""
    return format_missing_heavy_atoms_error(
        pose.packed_block_types.active_block_types,
        _host_array(pose.block_type_ind),
        _host_array(pose.block_coord_offset),
        _host_array(pose.coords),
        _host_array(block_has_missing_atoms),
        pdb_info=getattr(pose, "pdb_info", None),
    )


def format_missing_ligand_atoms_error(pose, block_has_missing_atoms) -> str | None:
    """Return an error string if any non-polymer block has missing heavy atoms."""
    bad = format_missing_block_atoms(
        pose.packed_block_types.active_block_types,
        _host_array(pose.block_type_ind),
        _host_array(pose.block_coord_offset),
        _host_array(pose.coords),
        _host_array(block_has_missing_atoms),
        pdb_info=getattr(pose, "pdb_info", None),
        skip_polymer=True,
    )
    if not bad:
        return None
    return (
        "Ligand (non-polymer) block(s) have missing heavy atoms; "
        "the available construction frames cannot place them. "
        "Provide enough resolved anchors or a complete ligand structure "
        "before calling pose_stack_from_atom_array:\n  " + "\n  ".join(bad)
    )


def format_nan_coords_error(pose, nan_atom_mask) -> str | None:
    """Return a descriptive error string for flagged NaN real atoms, or None."""
    mask = _host_array(nan_atom_mask)
    if not mask.any():
        return None
    active_block_types = pose.packed_block_types.active_block_types
    block_type_ind = _host_array(pose.block_type_ind)
    block_coord_offset = _host_array(pose.block_coord_offset)
    pdb_info = getattr(pose, "pdb_info", None)
    bad = []
    for pi, at_idx in zip(*np.nonzero(mask)):
        pi, at_idx = int(pi), int(at_idx)
        valid_blocks = np.flatnonzero(block_type_ind[pi] >= 0)
        sel = np.flatnonzero(block_coord_offset[pi, valid_blocks] <= at_idx)
        if sel.size == 0:
            continue
        bi = int(valid_blocks[sel[-1]])
        offset = at_idx - int(block_coord_offset[pi, bi])
        bt = active_block_types[int(block_type_ind[pi, bi])]
        atom_name = (
            bt.atoms[offset].name if 0 <= offset < len(bt.atoms) else f"#{offset}"
        )
        label = _pdb_block_label(pdb_info, pi, bi)
        bad.append(
            f"pose={pi} block={bi} bt={bt.name}{label} atom={atom_name} "
            f"(global_atom_idx={at_idx})"
        )
    tail = f"\n  ... and {len(bad) - 20} more" if len(bad) > 20 else ""
    return (
        "NaN coordinates produced by pose_stack_from_atom_array:\n  "
        + "\n  ".join(bad[:20])
        + tail
    )


def real_block_atoms(
    block_type_ind: np.ndarray, n_atoms_per_type: np.ndarray, max_n_atoms: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pose, block, atom)`` index arrays for every real atom."""
    safe = np.maximum(block_type_ind, 0)
    n_atoms = np.where(block_type_ind >= 0, n_atoms_per_type[safe], 0)
    real = np.arange(max_n_atoms) < n_atoms[..., None]
    return tuple(x.astype(np.int64) for x in np.nonzero(real))


def map_source_atoms_host(
    active_block_types,
    old_types: np.ndarray,
    old_offsets: np.ndarray,
    new_types: np.ndarray,
    pose: np.ndarray,
    block: np.ndarray,
    atom: np.ndarray,
) -> np.ndarray:
    """Map each real atom in a packed pose back to its source pose atom index (-1 if new)."""
    source = old_offsets[pose, block].astype(np.int64) + atom
    retyped = (old_types != new_types)[pose, block]
    for i in np.flatnonzero(retyped).tolist():
        p, b, a = int(pose[i]), int(block[i]), int(atom[i])
        name = active_block_types[int(new_types[p, b])].atoms[a].name
        old = active_block_types[int(old_types[p, b])].atom_to_idx.get(name)
        source[i] = -1 if old is None else int(old_offsets[p, b]) + old
    return source


def plan_optimized_leaf_dihedrals(
    active_block_types,
    n_atoms_per_type: np.ndarray,
    atom_is_hydrogen: np.ndarray,
    max_n_atoms: int,
    anc_uaids: np.ndarray,
    atom_downstream_of_conn: np.ndarray,
    old_types: np.ndarray,
    old_offsets: np.ndarray,
    old_coords: np.ndarray,
    packed_types: np.ndarray,
    packed_offsets: np.ndarray,
    packed_connections: np.ndarray,
    packed_coords: np.ndarray,
    *,
    flip_NHQ: bool = False,
):
    """Measure primary-frame dihedrals for atoms moved by optH.

    Returns a dictionary with ``retyped``, ``dihedrals`` (matching
    ``packed_coords.shape[:2]`` and ``packed_coords.dtype``), ``moved`` tuple
    ``(pose, block, atom, ind, frame, framed)``, and ``source`` mapping arrays.
    """
    retyped = bool(flip_NHQ and np.any(packed_types != old_types))
    pose, block, atom = real_block_atoms(packed_types, n_atoms_per_type, max_n_atoms)
    ind = packed_offsets[pose, block].astype(np.int64) + atom
    types = packed_types[pose, block].astype(np.int64)
    if retyped:
        source = map_source_atoms_host(
            active_block_types,
            old_types,
            old_offsets,
            packed_types,
            pose,
            block,
            atom,
        )
        has_source = source >= 0
        ref_coords = np.full_like(packed_coords, np.nan)
        ref_coords[pose[has_source], ind[has_source]] = old_coords[
            pose[has_source], source[has_source]
        ]
    else:
        source = ind
        has_source = np.ones_like(ind, dtype=bool)
        ref_coords = old_coords

    displacement = np.linalg.norm(
        packed_coords[pose, ind] - ref_coords[pose, ind], axis=-1
    )
    moved = ~has_source | (displacement > MOVED_TOLERANCE)
    if not flip_NHQ:
        moved &= atom_is_hydrogen[types, atom] != 0

    m_pose, m_block, m_atom, m_ind, m_types = (
        x[moved] for x in (pose, block, atom, ind, types)
    )
    if len(m_ind):
        from tmol_core.chemical.atom_resolution import resolve_selected_uaids

        _, flat, ok = resolve_selected_uaids(
            anc_uaids[m_types, m_atom],
            m_pose[:, None],
            m_block[:, None],
            packed_types,
            packed_offsets,
            packed_connections,
            atom_downstream_of_conn,
        )
        frame = np.where(ok, flat, -1)
        framed = (frame >= 0).all(axis=1)
        frame_coords = packed_coords[m_pose[:, None], np.maximum(frame, 0)].astype(
            np.float64
        )
        measured = numpy_coord_dihedrals(
            frame_coords[:, 2],
            frame_coords[:, 1],
            frame_coords[:, 0],
            packed_coords[m_pose, m_ind].astype(np.float64),
            output_dtype=np.float64,
        )
    else:
        frame = np.zeros((0, 3), dtype=np.int64)
        framed = np.zeros((0,), dtype=bool)
        measured = np.zeros((0,), dtype=np.float64)

    dihedrals = np.full(packed_coords.shape[:2], np.nan, dtype=packed_coords.dtype)
    if len(m_ind):
        dihedrals[m_pose[framed], m_ind[framed]] = measured[framed].astype(
            packed_coords.dtype
        )

    return {
        "retyped": retyped,
        "dihedrals": dihedrals,
        "pose": pose,
        "block": block,
        "atom": atom,
        "ind": ind,
        "source": source,
        "has_source": has_source,
        "moved_pose": m_pose,
        "moved_block": m_block,
        "moved_atom": m_atom,
        "moved_ind": m_ind,
        "frame": frame,
        "framed": framed,
    }


def iter_leaf_rebuild_waves(
    plan, initial_placed, block_shape, max_n_atoms, *, flip_NHQ
):
    """Yield ``(targets, missing_atoms)`` boolean masks outward from placed atoms.

    Each wave selects moved atoms whose primary construction frame is already
    placed (or every remaining atom on the final/backup pass), matching both
    PyTorch and JAX differentiable optH reconstruction.
    """
    m_pose = plan["moved_pose"]
    m_block = plan["moved_block"]
    m_atom = plan["moved_atom"]
    m_ind = plan["moved_ind"]
    if not len(m_ind):
        return
    frame = plan["frame"]
    framed = plan["framed"]
    placed = np.array(initial_placed, dtype=bool, copy=True)
    placed[m_pose, m_ind] = False
    unbuilt = np.ones(len(m_ind), dtype=bool)
    while True:
        ready = unbuilt
        if flip_NHQ:
            ready = (
                unbuilt
                & framed
                & placed[m_pose[:, None], np.maximum(frame, 0)].all(axis=1)
            )
            if not np.any(ready):
                ready = unbuilt
        targets = np.zeros((*block_shape, max_n_atoms), dtype=bool)
        targets[m_pose[ready], m_block[ready], m_atom[ready]] = True
        yield targets, ~placed
        placed[m_pose[ready], m_ind[ready]] = True
        unbuilt &= ~ready
        if not flip_NHQ or not np.any(unbuilt):
            break


def build_new_for_old_atom_map(plan, old_coords_shape):
    """Map each input pose atom index to its index in the retyped pose (-1 if gone)."""
    new_for_old = np.full(old_coords_shape[:2], -1, dtype=np.int64)
    has_source = plan["has_source"]
    new_for_old[plan["pose"][has_source], plan["source"][has_source]] = plan["ind"][
        has_source
    ]
    return new_for_old


def remap_atom_mapping(details, new_for_old):
    """Retain mapped atoms that survive retyping and update their pose indices."""
    from tmol_core.runtime import backend_for_array

    if new_for_old is None or "ps_atom_mapping" not in details:
        return
    ps = details["ps_atom_mapping"]
    runtime = backend_for_array(ps)
    new = new_for_old[ps[:, 0], ps[:, 1]]
    kept = new >= 0
    details["can_atom_mapping"] = details["can_atom_mapping"][kept]
    details["ps_atom_mapping"] = runtime.stack(
        (ps[kept, 0], runtime.cast(new[kept], ps.dtype)), axis=1
    )


def run_optimize_hydrogens(
    pose_stack,
    *,
    pack,
    measure_plan,
    scatter_retyped,
    rebuild_wave,
    to_numpy,
    replace_pose,
    to_device_int64,
    flip_NHQ=False,
):
    """Run the two-phase differentiable optH pipeline shared by Torch and JAX.

    Phase 1 runs discrete optH packing/minimization via ``pack`` and measures
    moved-leaf dihedrals via ``measure_plan``. Phase 2 scatters retained input
    atoms (if any residue was retyped) and rebuilds moved leaves wave-by-wave
    with measured dihedrals while preserving input coordinate gradients.
    """
    packed = pack(pose_stack)
    plan = measure_plan(pose_stack, packed)
    pbt = packed.packed_block_types
    retyped = plan["retyped"]
    coords = scatter_retyped(pose_stack, packed, plan) if retyped else pose_stack.coords
    initial_placed = ~np.isnan(to_numpy(coords)).any(axis=-1)
    for targets, missing_atoms in iter_leaf_rebuild_waves(
        plan,
        initial_placed,
        packed.block_type_ind.shape,
        pbt.max_n_atoms,
        flip_NHQ=flip_NHQ,
    ):
        coords = rebuild_wave(packed, coords, targets, missing_atoms, plan["dihedrals"])
    result = replace_pose(packed if retyped else pose_stack, pose_stack, coords)
    if not retyped:
        return result, None
    new_for_old = build_new_for_old_atom_map(plan, pose_stack.coords.shape)
    return result, to_device_int64(new_for_old)


def measure_opth_dihedrals_pose(
    pose_stack, packed, anc_uaids, downstream, *, flip_NHQ: bool = False
):
    """Measure moved-leaf dihedrals between ``pose_stack`` and ``packed`` via ``to_numpy``."""
    from tmol_core.runtime import to_numpy

    pbt = packed.packed_block_types
    return plan_optimized_leaf_dihedrals(
        pbt.active_block_types,
        to_numpy(pbt.n_atoms),
        to_numpy(pbt.atom_is_hydrogen),
        pbt.max_n_atoms,
        to_numpy(anc_uaids),
        to_numpy(downstream),
        to_numpy(pose_stack.block_type_ind),
        to_numpy(pose_stack.block_coord_offset),
        to_numpy(pose_stack.coords),
        to_numpy(packed.block_type_ind),
        to_numpy(packed.block_coord_offset),
        to_numpy(packed.inter_residue_connections),
        to_numpy(packed.coords),
        flip_NHQ=flip_NHQ,
    )


def optimize_hydrogens_pose(
    pose_stack, *, pack, measure_plan, rebuild_wave, flip_NHQ: bool = False
):
    """Backend-agnostic wrapper over :func:`run_optimize_hydrogens`."""
    be, device = pose_stack._backend(), pose_stack.device

    def scatter_retyped(orig, packed, plan):
        src = plan["has_source"]
        p = be.from_numpy(plan["pose"][src], device=device, dtype=be.idx_dtype)
        dst = be.from_numpy(plan["ind"][src], device=device, dtype=be.idx_dtype)
        s = be.from_numpy(plan["source"][src], device=device, dtype=be.idx_dtype)
        base = be.full(
            packed.coords.shape, float("nan"), dtype=packed.coords.dtype, device=device
        )
        return be.scatter_set(base, (p, dst), orig.coords[p, s])

    def replace_pose(base, orig, coords):
        return base.replace(
            coords=coords, pdb_info=orig.pdb_info, constraint_set=orig.constraint_set
        )

    return run_optimize_hydrogens(
        pose_stack,
        pack=pack,
        measure_plan=measure_plan,
        scatter_retyped=scatter_retyped,
        rebuild_wave=rebuild_wave,
        to_numpy=be.to_numpy,
        replace_pose=replace_pose,
        to_device_int64=lambda arr: be.from_numpy(
            arr, device=device, dtype=be.idx_dtype
        ),
        flip_NHQ=flip_NHQ,
    )


def minimize_proton_chis_pose(pose_stack, sfxn, *, move_map_cls, run_kin_min):
    """Minimize only proton-chi torsions on ``pose_stack`` using shared options."""
    from tmol_core.kinematics.fold_forest import FoldForest

    be, pbt = pose_stack._backend(), pose_stack.packed_block_types
    max_n_torsions = max((len(bt.torsions) for bt in pbt.active_block_types), default=0)
    if not max_n_torsions:
        return pose_stack
    types = be.to_numpy(pose_stack.block_type_ind)
    selected = (types >= 0)[..., None] & proton_chi_torsion_mask(
        pbt.active_block_types, max_n_torsions
    )[np.maximum(types, 0)]
    if not np.any(selected):
        return pose_stack
    mm = move_map_cls.from_pose_stack(pose_stack)
    mm.set_move_named_torsion_for_blocks(*np.nonzero(selected))
    return run_kin_min(
        pose_stack,
        sfxn,
        FoldForest.reasonable_fold_forest(pose_stack),
        mm,
        optimizer_kwargs=PROTON_CHI_MIN_OPTIONS,
    )


def input_packer_atoms_for_context(context, *, include_na=False):
    """Return the per-residue-type side-chain mask placed by packing samplers."""
    from functools import partial
    from tmol_core.pack.input_completion import packer_atom_mask
    from tmol_core.pack.samplers import FixedAAChiSampler, _annotate_residue_kinematics
    from tmol_core.runtime import backend_for_pose

    be = backend_for_pose(context.packed_block_types)
    return partial(
        packer_atom_mask,
        samplers=(
            context._dunbrack_sampler,
            FixedAAChiSampler(),
            context._na_sampler if include_na else None,
        ),
        prepare_kinematics=partial(_annotate_residue_kinematics, backend=be),
    )
