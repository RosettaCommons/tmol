"""Host chemistry and identity plans for heterogeneous pose concatenation."""

from dataclasses import dataclass, replace

import numpy

from tmol_core.io.pdb_writing import default_chain_labels
from tmol_core.io.split_block_mapping import SplitBlockMapping
from tmol_core.runtime import to_numpy


def is_leading_run(items, of) -> bool:
    """Whether ``items`` begin ``of``, as the same objects."""
    return items is of or (
        len(items) <= len(of) and all(a is b for a, b in zip(items, of))
    )


@dataclass(frozen=True)
class ConcatenationLayout:
    n_poses: int
    max_n_blocks: int
    max_n_atoms: int
    pose_offsets: numpy.ndarray


def concatenation_layout(pose_stacks):
    """Describe padding and original batch offsets without reading coordinates."""
    counts = numpy.asarray([ps.n_poses for ps in pose_stacks], dtype=numpy.int64)
    return ConcatenationLayout(
        int(counts.sum()),
        max(ps.max_n_blocks for ps in pose_stacks),
        max(ps.coords.shape[1] for ps in pose_stacks),
        numpy.cumsum(counts) - counts,
    )


def widest_packed_block_types(pose_stacks):
    """The packed block types over the largest chemical database.

    Databases grow only by appending residues; each must be a leading run of it.
    """
    widest = max(
        (ps.packed_block_types for ps in pose_stacks),
        key=lambda pbt: (len(pbt.chem_db.residues), pbt.n_types),
    )
    for ps in pose_stacks:
        residues = ps.packed_block_types.chem_db.residues
        if not is_leading_run(residues, widest.chem_db.residues):
            raise ValueError(
                "pose stacks were built from chemical databases neither of "
                "which extends the other; build them from one context"
            )
    return widest


def merged_block_types(pose_stacks):
    """First-seen residue identities in stable name order."""
    by_name = {}
    for pose in pose_stacks:
        for block_type in pose.packed_block_types.active_block_types:
            by_name.setdefault(block_type.name, block_type)
    return list(by_name.values())


def concatenate_split_mapping(packed_block_types, pose_stacks):
    """Concatenate split-block metadata and remap original block types."""
    if not any(
        pose_stack.split_block_mapping is not None
        and pose_stack.split_block_mapping.entries
        for pose_stack in pose_stacks
    ):
        return None

    block_type_index_by_name = {
        block_type.name: index
        for index, block_type in enumerate(packed_block_types.active_block_types)
    }
    combined_entries = []
    pose_offset = 0
    for pose_stack in pose_stacks:
        mapping = pose_stack.split_block_mapping
        if mapping is not None:
            source_block_types = pose_stack.packed_block_types.active_block_types
            combined_entries.extend(
                replace(
                    entry,
                    pose_ind=pose_offset + entry.pose_ind,
                    orig_block_type_ind=block_type_index_by_name[
                        source_block_types[entry.orig_block_type_ind].name
                    ],
                )
                for entry in mapping.entries
            )
        pose_offset += pose_stack.n_poses

    return SplitBlockMapping(entries=tuple(combined_entries))


def _pdb_field(pose, name: str):
    info = getattr(pose, "pdb_info", None)
    return None if info is None else getattr(info, name)


def _default_block_metadata(pose, name: str, max_n_blocks: int) -> numpy.ndarray:
    """Synthesize standard single-pose PDB metadata for real residues when missing."""
    bti = getattr(pose, "block_type_ind", None)
    if bti is not None:
        bti_np = to_numpy(bti)
        real = bti_np != -1
        n_blocks = bti_np.shape[1]
    else:
        n_blocks = getattr(pose, "max_n_blocks", max_n_blocks)
        real = numpy.ones((pose.n_poses, n_blocks), dtype=bool)
    cid = getattr(pose, "chain_id", None)
    chain_np = (
        to_numpy(cid).astype(numpy.int64, copy=False)
        if cid is not None
        else numpy.zeros((pose.n_poses, n_blocks), dtype=numpy.int64)
    )
    if name == "chain_labels":
        out = numpy.full((pose.n_poses, n_blocks), "", dtype=object)
        if numpy.any(real):
            real_c = chain_np[real]
            out[real] = default_chain_labels(int(real_c.max()) + 1)[real_c]
        return out
    out = numpy.zeros((pose.n_poses, n_blocks), dtype=int)
    for p_idx in range(pose.n_poses):
        counts: dict[int, int] = {}
        for b_idx in numpy.flatnonzero(real[p_idx]):
            c_idx = int(chain_np[p_idx, b_idx])
            nxt = counts.get(c_idx, 0) + 1
            counts[c_idx] = nxt
            out[p_idx, b_idx] = nxt
    return out


def concatenate_pdb_info(pose_stacks, n_poses, ps_offsets, max_n_blocks):
    """Return common metadata fields, retaining mature padding and optional fields."""
    ps_offsets = numpy.asarray(ps_offsets, dtype=numpy.int64)
    max_n_atoms = max(ps.coords.shape[1] for ps in pose_stacks)
    block_shape, atom_shape = (n_poses, max_n_blocks), (n_poses, max_n_atoms)
    optional_block_specs = (
        ("residue_labels", 0, int),
        ("residue_insertion_codes", "", object),
        ("chain_labels", "", object),
        ("metal_origins", None, object),
    )
    fields = {
        name: (
            numpy.full(block_shape, fill, dtype=dtype)
            if any(_pdb_field(ps, name) is not None for ps in pose_stacks)
            else None
        )
        for name, fill, dtype in optional_block_specs
    }
    # Atom-level metadata is always materialized so PDB export never indexes None.
    fields["atom_occupancy"] = numpy.full(atom_shape, 1.0, dtype=numpy.float32)
    # Concatenation historically pads B factors with zero, independently
    # of the default applied when reading atoms with absent B factors.
    fields["atom_b_factor"] = numpy.full(atom_shape, 0.0, dtype=numpy.float32)
    annotations = [_pdb_field(ps, "residue_annotations") for ps in pose_stacks]
    fields["residue_annotations"] = (
        numpy.zeros(block_shape, dtype=annotations[0].dtype)
        if all(a is not None for a in annotations)
        and len({a.dtype for a in annotations}) == 1
        else None
    )
    for pose, offset in zip(pose_stacks, ps_offsets):
        for name, destination in fields.items():
            if destination is None:
                continue
            value = _pdb_field(pose, name)
            if value is None:
                if name in ("chain_labels", "residue_labels"):
                    value = _default_block_metadata(pose, name, max_n_blocks)
                else:
                    continue
            width = value.shape[1]
            if width > destination.shape[1]:
                raise ValueError(
                    f"pdb_info.{name} width {width} exceeds destination width "
                    f"{destination.shape[1]}"
                )
            destination[offset : offset + pose.n_poses, :width] = value
    return fields
