"""Host plans for fragment identity, named bonds and original block recovery."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import attr
import numpy as np

from tmol_core.io.split_block_mapping import SplitBlockEntry, SplitBlockMapping
from tmol_core.runtime import backend_for_array
from ._fragmentation import FragmentedLigandPoseMapping


def resolve_fragment_mapping(mapping, residue_labels, block_types, active_block_types):
    """Resolve temporary author labels and require consistent model topology."""

    resolved_blocks = []
    temporary_to_actual: dict[int, int] = {}
    for record in mapping.blocks:
        candidates = np.flatnonzero(
            residue_labels[record.pose_index] == record.pose_residue_label
        ).tolist()
        if len(candidates) != 1:
            raise ValueError(
                f"Could not uniquely map {record.fragment_name} "
                f"{record.chain_label}:{record.residue_label}{record.insertion_code}; "
                f"found blocks {candidates}"
            )
        actual_index = candidates[0]
        block_type_index = int(block_types[record.pose_index, actual_index])
        block_type = active_block_types[block_type_index]
        if block_type.name != record.fragment_name:
            raise ValueError(
                f"Mapped residue label {record.pose_residue_label} to "
                f"{block_type.name}, expected {record.fragment_name}"
            )
        previous_index = temporary_to_actual.setdefault(
            record.block_index, actual_index
        )
        if previous_index != actual_index:
            raise ValueError(
                "Fragmented AtomArrayStack models must have identical block "
                "topology; fragment block indices differ between models"
            )
        resolved_blocks.append(replace(record, block_index=actual_index))

    mapping = FragmentedLigandPoseMapping(
        blocks=tuple(resolved_blocks),
        connection_pairs=tuple(
            (
                temporary_to_actual[block_a],
                name_a,
                temporary_to_actual[block_b],
                name_b,
            )
            for block_a, name_a, block_b, name_b in mapping.connection_pairs
        ),
    )
    return mapping


def connect_fragment_ports(mapping, block_types, active_block_types, connections):
    """Install named cut bonds while rejecting already occupied ports."""
    out = np.array(connections, copy=True)
    for pose in range(len(block_types)):
        for left, name_left, right, name_right in mapping.connection_pairs:
            left_type = active_block_types[block_types[pose, left]]
            right_type = active_block_types[block_types[pose, right]]
            lc = left_type.connection_to_cidx[name_left]
            rc = right_type.connection_to_cidx[name_right]
            for block, port, name in ((left, lc, name_left), (right, rc, name_right)):
                if np.any(out[pose, block, port] != -1):
                    raise ValueError(
                        f"fragment connection {block}:{name} is already occupied"
                    )
            out[pose, left, lc] = right, rc
            out[pose, right, rc] = left, lc
    return out


def missing_original_type_names(mapping, block_types, active_block_types):
    """List absent original types in deterministic first occurrence order."""
    active = {block.name for block in active_block_types}
    names = {}
    for record in mapping.blocks:
        fragment = active_block_types[
            block_types[record.pose_index, record.block_index]
        ]
        original = fragment.name.rsplit(".", 1)[0]
        if original not in active:
            names.setdefault(original, None)
    return tuple(names)


def build_split_block_mapping(mapping, block_types, active_block_types):
    """Map fragment atoms and distinct physical ligands to their original identity."""
    by_name = {block.name: i for i, block in enumerate(active_block_types)}
    groups, counts, entries = {}, {}, []
    for record in mapping.blocks:
        pose, block = record.pose_index, record.block_index
        fragment = active_block_types[block_types[pose, block]]
        original_name = fragment.name.rsplit(".", 1)[0]
        # Repeated instances of the same ligand type remain separate molecules.
        key = (
            pose,
            original_name,
            record.chain_label,
            record.residue_label,
            record.insertion_code,
        )
        if key not in groups:
            groups[key] = counts.get(pose, 0)
            counts[pose] = groups[key] + 1
        original_index = by_name[original_name]
        original = active_block_types[original_index]
        entries.append(
            SplitBlockEntry(
                pose_ind=pose,
                block_ind=block,
                group_ind=groups[key],
                orig_block_type_ind=original_index,
                split_to_orig_atom_inds=np.array(
                    [original.atom_to_idx[a.name] for a in fragment.atoms], np.int32
                ),
                orig_residue_label=record.residue_label,
                orig_chain_label=record.chain_label,
                orig_ins_code=record.insertion_code,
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
    pose0_entries = [e for e in sbm.entries if e.pose_ind == 0]
    if not pose0_entries:
        return result
    for attr_name, values in (
        ("chain_id", [str(e.orig_chain_label) for e in pose0_entries]),
        (
            "res_name",
            [
                str(active_block_types[e.orig_block_type_ind].name)
                for e in pose0_entries
            ],
        ),
        ("ins_code", [str(e.orig_ins_code) for e in pose0_entries]),
    ):
        arr = getattr(result, attr_name)
        max_len = max((len(v) for v in values), default=0)
        if arr.dtype.kind == "U" and max_len > arr.dtype.itemsize // 4:
            result.set_annotation(attr_name, arr.astype(f"<U{max_len}"))
    atom_blocks = None if block_for_atom is None else np.asarray(block_for_atom)

    for entry in pose0_entries:
        orig_name = active_block_types[entry.orig_block_type_ind].name
        if atom_blocks is not None:
            fragment_atoms = atom_blocks == entry.block_ind
        else:
            pose_res_label = int(residue_labels[entry.pose_ind, entry.block_ind])
            frag_name = active_block_types[
                int(block_types[entry.pose_ind, entry.block_ind])
            ].name
            fragment_atoms = (result.res_id == pose_res_label) & (
                result.res_name == frag_name
            )
            if chain_labels is not None:
                fragment_atoms &= (
                    result.chain_id == chain_labels[entry.pose_ind, entry.block_ind]
                )
            if insertion_codes is not None:
                fragment_atoms &= (
                    result.ins_code == insertion_codes[entry.pose_ind, entry.block_ind]
                )
        result.res_name[fragment_atoms] = orig_name
        result.res_id[fragment_atoms] = entry.orig_residue_label
        result.chain_id[fragment_atoms] = entry.orig_chain_label
        result.ins_code[fragment_atoms] = entry.orig_ins_code
    return result


def build_split_block_mapping_for_pose(
    pose_stack: Any, resolved_mapping: FragmentedLigandPoseMapping
) -> tuple[Any, SplitBlockMapping]:
    """Extend ``pose_stack``'s palette with original types and build its mapping."""
    from tmol_core.chemical.restypes import cached_refined_from_raw

    backend = backend_for_array(pose_stack.coords)
    pbt = pose_stack.packed_block_types
    types = backend.to_numpy(pose_stack.block_type_ind)
    missing = missing_original_type_names(
        resolved_mapping, types, pbt.active_block_types
    )
    if missing:
        if pbt._restype_context is not None:
            by_name = {r.name: r for r in pbt.restype_set.residue_types}
            added = []
            for name in missing:
                if name not in by_name:
                    raise ValueError(
                        f"Original block type {name!r} not found in ResidueTypeSet"
                    )
                added.append(by_name[name])
            extended = list(pbt.active_block_types) + added
            new_pbt = type(pbt).from_restype_list(
                pbt.chem_db, pbt.restype_set, extended, device=pose_stack.device
            )
        else:
            by_name = {r.name: r for r in pbt.chem_db.residues}
            added = []
            for name in missing:
                if name not in by_name:
                    raise ValueError(
                        f"Original block type {name!r} not found in chemistry"
                    )
                added.append(cached_refined_from_raw(by_name[name]))
            with backend.device_scope(pose_stack.device):
                new_pbt = type(pbt).from_restypes(
                    pbt.chem_db,
                    (*pbt.active_block_types, *added),
                    device=pose_stack.device,
                )
        extra = new_pbt.max_n_conn - pose_stack.inter_residue_connections.shape[2]
        if extra > 0:
            conns = backend.pad(
                pose_stack.inter_residue_connections,
                ((0, 0), (0, 0), (0, extra), (0, 0)),
                value=-1,
            )
            pose_stack = attr.evolve(
                pose_stack, packed_block_types=new_pbt, inter_residue_connections=conns
            )
        else:
            pose_stack = attr.evolve(pose_stack, packed_block_types=new_pbt)
        pbt = new_pbt
    return pose_stack, build_split_block_mapping(
        resolved_mapping, types, pbt.active_block_types
    )


def apply_fragment_connections_to_pose(
    pose_stack: Any, mapping: FragmentedLigandPoseMapping
) -> Any:
    """Install fragment cut-bonds, bond separations, and split-block mapping."""
    from tmol_core.pose.bond_separation import InterBlockBondsep

    backend = backend_for_array(pose_stack.coords)
    pbt = pose_stack.packed_block_types
    types = backend.to_numpy(pose_stack.block_type_ind)
    mapping = resolve_fragment_mapping(
        mapping, pose_stack.pdb_info.residue_labels, types, pbt.active_block_types
    )
    pose_stack, split_mapping = build_split_block_mapping_for_pose(pose_stack, mapping)
    pbt = pose_stack.packed_block_types
    if mapping.connection_pairs:
        conns_np = connect_fragment_ports(
            mapping,
            types,
            pbt.active_block_types,
            backend.to_numpy(pose_stack.inter_residue_connections),
        )
        conns = backend.from_numpy(
            conns_np, device=pose_stack.device, dtype=backend.dtype("int32")
        )
        distances = InterBlockBondsep.from_pbt(
            pbt, types, conns_np, device=pose_stack.device
        )
        coords = (
            backend.clone(pose_stack.coords)
            if backend.is_mutable
            else pose_stack.coords
        )
        pose_stack = attr.evolve(
            pose_stack,
            coords=coords,
            inter_residue_connections=conns,
            inter_block_bondsep=distances,
        )
    return attr.evolve(pose_stack, split_block_mapping=split_mapping)


def unsplit_pose_stack(pose_stack: Any) -> Any:
    """Reconstruct original blocks with a shared plan and differentiable gather."""
    from tmol_core.ligand.fragment_reconstruction import (
        reconstruction_plan,
        remap_constraints,
    )
    from tmol_core.pose.bond_separation import InterBlockBondsep

    mapping = pose_stack.split_block_mapping
    if mapping is None or not mapping.entries:
        return attr.evolve(pose_stack, split_block_mapping=None)
    backend = backend_for_array(pose_stack.coords)
    dev = pose_stack.device
    plan = reconstruction_plan(pose_stack, pose_stack.packed_block_types, mapping)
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
    coords = pose_stack.coords[pose_idx, backend.clip_min(source, 0)]
    coords = backend.where((source >= 0)[..., None], coords, 0)
    types = backend.from_numpy(plan.block_types, device=dev, dtype=i32)
    connections = backend.from_numpy(plan.connections, device=dev, dtype=i32)
    offsets = backend.from_numpy(plan.block_offsets, device=dev, dtype=i32)
    chains = backend.from_numpy(plan.chain_ids, device=dev, dtype=i32)
    distances = InterBlockBondsep.from_pbt(
        pose_stack.packed_block_types, plan.block_types, plan.connections, device=dev
    )
    return attr.evolve(
        pose_stack,
        coords=coords,
        block_type_ind=types,
        block_coord_offset=offsets,
        inter_residue_connections=connections,
        inter_block_bondsep=distances,
        chain_id=chains,
        pdb_info=plan.pdb_info,
        split_block_mapping=None,
        constraint_set=constraints,
    )


def recombine_fragmented_ligands_for_pose(structure: Any, pose_stack: Any) -> Any:
    """Restore original author identities using the pose's split-block map."""
    backend = backend_for_array(pose_stack.block_type_ind)
    pdb = pose_stack.pdb_info
    return recombine_fragmented_ligands(
        structure,
        pose_stack.split_block_mapping,
        pdb.residue_labels,
        backend.to_numpy(pose_stack.block_type_ind),
        pose_stack.packed_block_types.active_block_types,
        chain_labels=None if pdb is None else pdb.chain_labels,
        insertion_codes=None if pdb is None else pdb.residue_insertion_codes,
    )
