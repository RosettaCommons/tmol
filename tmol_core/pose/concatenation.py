"""Host chemistry and identity plans for heterogeneous pose concatenation."""

from dataclasses import dataclass, replace

import numpy as np

from tmol_core.io.pdb_writing import default_chain_labels
from tmol_core.io.split_block_mapping import SplitBlockMapping
from tmol_core.runtime import to_numpy

_OPTIONAL_BLOCK_FIELDS = (
    ("residue_labels", 0, int),
    ("residue_insertion_codes", "", object),
    ("chain_labels", "", object),
    ("metal_origins", None, object),
)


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
    pose_offsets: np.ndarray


def concatenation_layout(pose_stacks):
    """Describe padding and original batch offsets without reading coordinates."""
    counts = np.asarray([ps.n_poses for ps in pose_stacks], dtype=np.int64)
    return ConcatenationLayout(
        int(counts.sum()),
        max(ps.max_n_blocks for ps in pose_stacks),
        max(ps.coords.shape[1] for ps in pose_stacks),
        np.cumsum(counts) - counts,
    )


def widest_packed_block_types(pose_stacks):
    """The packed block types over the largest chemical database."""
    widest = max(
        (ps.packed_block_types for ps in pose_stacks),
        key=lambda pbt: (len(pbt.chem_db.residues), pbt.n_types),
    )
    for ps in pose_stacks:
        if not is_leading_run(
            ps.packed_block_types.chem_db.residues, widest.chem_db.residues
        ):
            raise ValueError(
                "pose stacks were built from chemical databases neither of "
                "which extends the other; build them from one context"
            )
    return widest


def merged_block_types(pose_stacks):
    """First-seen residue identities in stable name order."""
    by_name = {}
    for ps in pose_stacks:
        for bt in ps.packed_block_types.active_block_types:
            by_name.setdefault(bt.name, bt)
    return list(by_name.values())


def concatenate_split_mapping(packed_block_types, pose_stacks):
    """Concatenate split-block metadata and remap original block types."""
    if not any(
        ps.split_block_mapping is not None and ps.split_block_mapping.entries
        for ps in pose_stacks
    ):
        return None
    index_by_name = {
        bt.name: i for i, bt in enumerate(packed_block_types.active_block_types)
    }
    entries, offset = [], 0
    for ps in pose_stacks:
        if ps.split_block_mapping is not None:
            src = ps.packed_block_types.active_block_types
            entries.extend(
                replace(
                    e,
                    pose_ind=offset + e.pose_ind,
                    orig_block_type_ind=index_by_name[src[e.orig_block_type_ind].name],
                )
                for e in ps.split_block_mapping.entries
            )
        offset += ps.n_poses
    return SplitBlockMapping(entries=tuple(entries))


def _default_block_metadata(pose, name: str, max_n_blocks: int) -> np.ndarray:
    """Synthesize standard single-pose PDB metadata for real residues when missing."""
    bti = getattr(pose, "block_type_ind", None)
    if bti is not None:
        real = to_numpy(bti) != -1
        n_blocks = real.shape[1]
    else:
        n_blocks = getattr(pose, "max_n_blocks", max_n_blocks)
        real = np.ones((pose.n_poses, n_blocks), dtype=bool)
    cid = getattr(pose, "chain_id", None)
    chain_np = (
        to_numpy(cid, np.int64)
        if cid is not None
        else np.zeros((pose.n_poses, n_blocks), dtype=np.int64)
    )
    if name == "chain_labels":
        out = np.full((pose.n_poses, n_blocks), "", dtype=object)
        if real.any():
            real_c = chain_np[real]
            out[real] = default_chain_labels(int(real_c.max()) + 1)[real_c]
        return out
    out = np.zeros((pose.n_poses, n_blocks), dtype=int)
    for p in range(pose.n_poses):
        counts: dict[int, int] = {}
        for b in np.flatnonzero(real[p]):
            c = int(chain_np[p, b])
            counts[c] = out[p, b] = counts.get(c, 0) + 1
    return out


def _has_pdb_field(ps, name: str) -> bool:
    info = getattr(ps, "pdb_info", None)
    return info is not None and getattr(info, name) is not None


def _ann_dtype_matches(ps, dtype) -> bool:
    info = getattr(ps, "pdb_info", None)
    return (
        info is not None
        and info.residue_annotations is not None
        and info.residue_annotations.dtype == dtype
    )


def concatenate_pdb_info(pose_stacks, n_poses, ps_offsets, max_n_blocks):
    """Return common metadata fields, retaining mature padding and optional fields."""
    ps_offsets = np.asarray(ps_offsets, dtype=np.int64)
    block_shape = (n_poses, max_n_blocks)
    atom_shape = (n_poses, max(ps.coords.shape[1] for ps in pose_stacks))
    fields = {
        name: (
            np.full(block_shape, fill, dtype=dtype)
            if any(_has_pdb_field(ps, name) for ps in pose_stacks)
            else None
        )
        for name, fill, dtype in _OPTIONAL_BLOCK_FIELDS
    }
    fields["atom_occupancy"] = np.full(atom_shape, 1.0, dtype=np.float32)
    fields["atom_b_factor"] = np.full(atom_shape, 0.0, dtype=np.float32)
    first_info = getattr(next(iter(pose_stacks), None), "pdb_info", None)
    ann_dtype = (
        None
        if first_info is None or first_info.residue_annotations is None
        else first_info.residue_annotations.dtype
    )
    del first_info
    fields["residue_annotations"] = (
        np.zeros(block_shape, dtype=ann_dtype)
        if ann_dtype is not None
        and all(_ann_dtype_matches(ps, ann_dtype) for ps in pose_stacks)
        else None
    )
    for pose, offset in zip(pose_stacks, ps_offsets):
        info = getattr(pose, "pdb_info", None)
        for name, dest in fields.items():
            if dest is None:
                continue
            value = None if info is None else getattr(info, name)
            if value is None:
                if name not in ("chain_labels", "residue_labels"):
                    continue
                value = _default_block_metadata(pose, name, max_n_blocks)
            width = value.shape[1]
            if width > dest.shape[1]:
                raise ValueError(
                    f"pdb_info.{name} width {width} exceeds destination width "
                    f"{dest.shape[1]}"
                )
            dest[offset : offset + pose.n_poses, :width] = value
            value = None
        info = None
    return fields
