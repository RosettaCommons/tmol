"""Host plans for fragment identity, named bonds and original block recovery."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import attr
import numpy as np

from tmol_core.io.split_block_mapping import SplitBlockEntry, SplitBlockMapping
from tmol_core.pose.bond_separation import InterBlockBondsep
from tmol_core.runtime import backend_for_array
from ._fragmentation import FragmentedLigandPoseMapping


def resolve_fragment_mapping(mapping, residue_labels, block_types, active_block_types):
    """Resolve temporary author labels and require consistent model topology."""
    resolved, temp_to_actual = [], {}
    for r in mapping.blocks:
        cands = np.flatnonzero(
            residue_labels[r.pose_index] == r.pose_residue_label
        ).tolist()
        if len(cands) != 1:
            raise ValueError(
                f"Could not uniquely map {r.fragment_name} "
                f"{r.chain_label}:{r.residue_label}{r.insertion_code}; found blocks {cands}"
            )
        actual = cands[0]
        bt = active_block_types[int(block_types[r.pose_index, actual])]
        if bt.name != r.fragment_name:
            raise ValueError(
                f"Mapped residue label {r.pose_residue_label} to {bt.name}, expected {r.fragment_name}"
            )
        if temp_to_actual.setdefault(r.block_index, actual) != actual:
            raise ValueError(
                "Fragmented AtomArrayStack models must have identical block "
                "topology; fragment block indices differ between models"
            )
        resolved.append(replace(r, block_index=actual))

    return FragmentedLigandPoseMapping(
        blocks=tuple(resolved),
        connection_pairs=tuple(
            (temp_to_actual[ba], na, temp_to_actual[bb], nb)
            for ba, na, bb, nb in mapping.connection_pairs
        ),
    )


def connect_fragment_ports(mapping, block_types, active_block_types, connections):
    """Install named cut bonds while rejecting already occupied ports."""
    out, bt = np.array(connections, copy=True), active_block_types
    for p in range(len(block_types)):
        for left, name_l, right, name_r in mapping.connection_pairs:
            lc = bt[block_types[p, left]].connection_to_cidx[name_l]
            rc = bt[block_types[p, right]].connection_to_cidx[name_r]
            for blk, port, name in ((left, lc, name_l), (right, rc, name_r)):
                if np.any(out[p, blk, port] != -1):
                    raise ValueError(
                        f"fragment connection {blk}:{name} is already occupied"
                    )
            out[p, left, lc], out[p, right, rc] = (right, rc), (left, lc)
    return out


def missing_original_type_names(mapping, block_types, active_block_types):
    """List absent original types in deterministic first occurrence order."""
    active = {b.name for b in active_block_types}
    names = {}
    for r in mapping.blocks:
        orig = active_block_types[block_types[r.pose_index, r.block_index]].name.rsplit(
            ".", 1
        )[0]
        if orig not in active:
            names.setdefault(orig, None)
    return tuple(names)


def build_split_block_mapping(mapping, block_types, active_block_types):
    """Map fragment atoms and distinct physical ligands to their original identity."""
    by_name = {b.name: i for i, b in enumerate(active_block_types)}
    groups, counts, entries = {}, {}, []
    for r in mapping.blocks:
        p, b = r.pose_index, r.block_index
        frag = active_block_types[block_types[p, b]]
        orig_name = frag.name.rsplit(".", 1)[0]
        # Repeated instances of the same ligand type remain separate molecules.
        key = (p, orig_name, r.chain_label, r.residue_label, r.insertion_code)
        if key not in groups:
            counts[p] = groups[key] = counts.get(p, -1) + 1
        orig_idx = by_name[orig_name]
        orig = active_block_types[orig_idx]
        entries.append(
            SplitBlockEntry(
                pose_ind=p,
                block_ind=b,
                group_ind=groups[key],
                orig_block_type_ind=orig_idx,
                split_to_orig_atom_inds=np.array(
                    [orig.atom_to_idx[a.name] for a in frag.atoms], np.int32
                ),
                orig_residue_label=r.residue_label,
                orig_chain_label=r.chain_label,
                orig_ins_code=r.insertion_code,
            )
        )
    return SplitBlockMapping(tuple(entries))


def recombine_fragmented_ligands(
    structure,
    sbm,
    residue_labels,
    block_types,
    active_block_types,
    *,
    block_for_atom=None,
    chain_labels=None,
    insertion_codes=None,
):
    """Restore original author identities on exported fragment atoms."""
    if sbm is None or not sbm.entries:
        return structure
    result = structure.copy()
    pose0 = [e for e in sbm.entries if e.pose_ind == 0]
    if not pose0:
        return result
    bt = active_block_types
    for attr_name, values in (
        ("chain_id", (str(e.orig_chain_label) for e in pose0)),
        ("res_name", (str(bt[e.orig_block_type_ind].name) for e in pose0)),
        ("ins_code", (str(e.orig_ins_code) for e in pose0)),
    ):
        arr = getattr(result, attr_name)
        max_len = max((len(v) for v in values), default=0)
        if arr.dtype.kind == "U" and max_len > arr.dtype.itemsize // 4:
            result.set_annotation(attr_name, arr.astype(f"<U{max_len}"))
    atom_blocks = None if block_for_atom is None else np.asarray(block_for_atom)

    for e in pose0:
        p, b = e.pose_ind, e.block_ind
        if atom_blocks is not None:
            mask = atom_blocks == b
        else:
            mask = (result.res_id == int(residue_labels[p, b])) & (
                result.res_name == bt[int(block_types[p, b])].name
            )
            if chain_labels is not None:
                mask &= result.chain_id == chain_labels[p, b]
            if insertion_codes is not None:
                mask &= result.ins_code == insertion_codes[p, b]
        result.res_name[mask] = bt[e.orig_block_type_ind].name
        result.res_id[mask] = e.orig_residue_label
        result.chain_id[mask] = e.orig_chain_label
        result.ins_code[mask] = e.orig_ins_code
    return result


def build_split_block_mapping_for_pose(
    pose_stack: Any, resolved_mapping: FragmentedLigandPoseMapping
) -> tuple[Any, SplitBlockMapping]:
    """Extend ``pose_stack``'s palette with original types and build its mapping."""
    from tmol_core.chemical.restypes import cached_refined_from_raw

    backend, pbt = backend_for_array(pose_stack.coords), pose_stack.packed_block_types
    types = backend.to_numpy(pose_stack.block_type_ind)
    missing = missing_original_type_names(
        resolved_mapping, types, pbt.active_block_types
    )
    if missing:
        dev = pose_stack.device
        has_ctx = pbt._restype_context is not None
        by_name = {
            r.name: r
            for r in (
                pbt.restype_set.residue_types if has_ctx else pbt.chem_db.residues
            )
        }
        added = []
        for name in missing:
            if name not in by_name:
                label = "ResidueTypeSet" if has_ctx else "chemistry"
                raise ValueError(f"Original block type {name!r} not found in {label}")
            added.append(
                by_name[name] if has_ctx else cached_refined_from_raw(by_name[name])
            )
        all_types = (*pbt.active_block_types, *added)
        if has_ctx:
            new_pbt = type(pbt).from_restype_list(
                pbt.chem_db, pbt.restype_set, list(all_types), device=dev
            )
        else:
            with backend.device_scope(dev):
                new_pbt = type(pbt).from_restypes(pbt.chem_db, all_types, device=dev)
        extra = new_pbt.max_n_conn - pose_stack.inter_residue_connections.shape[2]
        updates: dict[str, Any] = {"packed_block_types": new_pbt}
        if extra > 0:
            updates["inter_residue_connections"] = backend.pad(
                pose_stack.inter_residue_connections,
                ((0, 0), (0, 0), (0, extra), (0, 0)),
                value=-1,
            )
        pose_stack, pbt = attr.evolve(pose_stack, **updates), new_pbt
    return pose_stack, build_split_block_mapping(
        resolved_mapping, types, pbt.active_block_types
    )


def apply_fragment_connections_to_pose(
    pose_stack: Any, mapping: FragmentedLigandPoseMapping
) -> Any:
    """Install fragment cut-bonds, bond separations, and split-block mapping."""
    backend = backend_for_array(pose_stack.coords)
    types = backend.to_numpy(pose_stack.block_type_ind)
    mapping = resolve_fragment_mapping(
        mapping,
        pose_stack.pdb_info.residue_labels,
        types,
        pose_stack.packed_block_types.active_block_types,
    )
    pose_stack, split_mapping = build_split_block_mapping_for_pose(pose_stack, mapping)
    pbt = pose_stack.packed_block_types
    if mapping.connection_pairs:
        dev = pose_stack.device
        conns_np = connect_fragment_ports(
            mapping,
            types,
            pbt.active_block_types,
            backend.to_numpy(pose_stack.inter_residue_connections),
        )
        bondsep = InterBlockBondsep.from_pbt(pbt, types, conns_np, device=dev)
        conns = backend.from_numpy(conns_np, device=dev, dtype=backend.dtype("int32"))
        coords = (
            backend.clone(pose_stack.coords)
            if backend.is_mutable
            else pose_stack.coords
        )
        pose_stack = attr.evolve(
            pose_stack,
            coords=coords,
            inter_residue_connections=conns,
            inter_block_bondsep=bondsep,
        )
    return attr.evolve(pose_stack, split_block_mapping=split_mapping)


def unsplit_pose_stack(pose_stack: Any) -> Any:
    """Reconstruct original blocks with a shared plan and differentiable gather."""
    from tmol_core.ligand.fragment_reconstruction import (
        reconstruction_plan,
        remap_constraints,
    )

    mapping = pose_stack.split_block_mapping
    if mapping is None or not mapping.entries:
        return attr.evolve(pose_stack, split_block_mapping=None)
    backend, dev, pbt = (
        backend_for_array(pose_stack.coords),
        pose_stack.device,
        pose_stack.packed_block_types,
    )
    plan = reconstruction_plan(pose_stack, pbt, mapping)
    constraints = pose_stack.constraint_set
    if constraints is not None:
        constraints = type(constraints)._from_topology(
            remap_constraints(constraints._topology(), plan.atom_destinations),
            constraints.constraint_params,
            constraints.constraint_functions,
            dev,
        )
    idx_dtype = backend.dtype("int64" if backend.name == "torch" else "int32")
    i32 = backend.dtype("int32")
    source = backend.from_numpy(plan.coordinate_sources, device=dev, dtype=idx_dtype)
    pose_idx = backend.arange(len(pose_stack), dtype=idx_dtype, device=dev)[:, None]
    coords = backend.where(
        (source >= 0)[..., None],
        pose_stack.coords[pose_idx, backend.clip_min(source, 0)],
        0,
    )
    types, connections, offsets, chains = (
        backend.from_numpy(arr, device=dev, dtype=i32)
        for arr in (
            plan.block_types,
            plan.connections,
            plan.block_offsets,
            plan.chain_ids,
        )
    )
    return attr.evolve(
        pose_stack,
        coords=coords,
        block_type_ind=types,
        block_coord_offset=offsets,
        inter_residue_connections=connections,
        inter_block_bondsep=InterBlockBondsep.from_pbt(
            pbt, plan.block_types, plan.connections, device=dev
        ),
        chain_id=chains,
        pdb_info=plan.pdb_info,
        split_block_mapping=None,
        constraint_set=constraints,
    )


def recombine_fragmented_ligands_for_pose(structure: Any, pose_stack: Any) -> Any:
    """Restore original author identities using the pose's split-block map."""
    backend, pdb = backend_for_array(pose_stack.block_type_ind), pose_stack.pdb_info
    return recombine_fragmented_ligands(
        structure,
        pose_stack.split_block_mapping,
        pdb.residue_labels,
        backend.to_numpy(pose_stack.block_type_ind),
        pose_stack.packed_block_types.active_block_types,
        chain_labels=None if pdb is None else pdb.chain_labels,
        insertion_codes=None if pdb is None else pdb.residue_insertion_codes,
    )
