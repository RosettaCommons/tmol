"""Shared host assembly of conformer forests and generational scan plans."""

from dataclasses import dataclass
import numpy

KINFOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")


@dataclass(frozen=True)
class ConformerLayout:
    n_atoms: numpy.ndarray
    offsets: numpy.ndarray
    total: int
    forest: numpy.ndarray
    nodes: numpy.ndarray
    scans: numpy.ndarray
    gens: numpy.ndarray
    ideal_indices: numpy.ndarray


def prepare_conformer_layout(
    metadata, max_n_atoms, n_atoms_by_type, conformer_type, coordinate_offsets=None
):
    """Plan arbitrary residue conformers behind one shared virtual root.

    Optional coordinate offsets address an existing pose layout; the forest's
    internal atom numbering remains compact. ``ideal_indices`` addresses flattened
    per-type KFO ideal-DOF rows, excluding the virtual root. No coordinate physics
    is executed.
    """
    types = numpy.asarray(conformer_type, dtype=numpy.int32)
    n_atoms = numpy.asarray(n_atoms_by_type, dtype=numpy.int32)[types]
    ends = numpy.cumsum(n_atoms, dtype=numpy.int64)
    total = int(ends[-1]) if len(ends) else 0
    if total >= numpy.iinfo(numpy.int32).max:
        raise ValueError(
            "Conformer atoms exceed 32-bit index capacity; reduce the sampling budget"
        )
    offsets = ends - n_atoms
    if coordinate_offsets is None:
        coordinate_offsets = offsets
    forest, ideal_indices = compact_conformer_forest(
        metadata,
        max_n_atoms,
        types,
        total,
        n_atoms,
        coordinate_offsets,
        return_ideal_indices=True,
    )
    nodes, scans, gens = construct_conformer_scans(metadata, types, offsets)
    return ConformerLayout(
        n_atoms, offsets, total, forest, nodes, scans, gens, ideal_indices
    )


def _gather_segments(flat, type_offsets, starts, lengths, out):
    """Gather variable-length runs directly from the padded per-type table."""
    offsets = numpy.cumsum(lengths, dtype=numpy.int64) - lengths
    if out.size == 0:
        return offsets
    indices = numpy.repeat(type_offsets + starts - offsets, lengths)
    indices += numpy.arange(indices.size, dtype=numpy.int64)
    numpy.take(flat, indices, out=out)
    return offsets


def construct_conformer_scans(
    metadata, block_type_ind_for_conf, n_atoms_offset_for_conf
):
    """Merge residue scans in generation order, preserving the shared root."""
    types = block_type_ind_for_conf
    bounds = metadata.gens[types]
    generations = bounds.sum(axis=0)
    node_count, scan_count = generations[-1] if len(generations) else (0, 0)
    nodes = numpy.empty(node_count, dtype=numpy.int32)
    scans = numpy.empty(scan_count, dtype=numpy.int32)
    types_i64 = types.astype(numpy.int64, copy=False)
    nodes_flat = metadata.nodes.reshape(-1)
    scans_flat = metadata.scans.reshape(-1)
    node_type_off = types_i64 * metadata.nodes.shape[1]
    scan_type_off = types_i64 * metadata.scans.shape[1]
    atom_off_i32 = numpy.asarray(n_atoms_offset_for_conf, dtype=numpy.int32)
    for gen in range(len(generations) - 1):
        starts = bounds[:, gen]
        n_nodes, n_scans = (bounds[:, gen + 1] - starts).T
        n_first, n_last = generations[gen : gen + 2, 0]
        n_out = nodes[n_first:n_last]
        offsets = _gather_segments(
            nodes_flat, node_type_off, starts[:, 0], n_nodes, n_out
        )
        if n_out.size:
            numpy.add(
                n_out,
                numpy.repeat(atom_off_i32, n_nodes),
                out=n_out,
                where=n_out != 0,
            )
        s_first, s_last = generations[gen : gen + 2, 1]
        s_out = scans[s_first:s_last]
        _gather_segments(scans_flat, scan_type_off, starts[:, 1], n_scans, s_out)
        if s_out.size:
            s_out += numpy.repeat(offsets.astype(numpy.int32, copy=False), n_scans)
    return nodes, scans, generations


def _load_rotamer_parents(
    parents, n_atoms_total, n_atoms_for_rot, n_atoms_offset_for_rot
):
    """Compact parent indices while joining conformers at a virtual root."""
    compact_arr = numpy.zeros((n_atoms_total + 1,), dtype=numpy.int32)
    atom_is_real = numpy.arange(parents.shape[1]) < n_atoms_for_rot[:, None]
    offsets = numpy.repeat(
        n_atoms_offset_for_rot[: n_atoms_for_rot.shape[0]], n_atoms_for_rot
    )
    rotamer_starts = numpy.cumsum(n_atoms_for_rot) - n_atoms_for_rot
    rotamer_starts = rotamer_starts[n_atoms_for_rot > 0]
    offsets[rotamer_starts] = 1
    compact_arr[1:] = parents[atom_is_real] + offsets
    return compact_arr


def compact_conformer_forest(
    metadata,
    max_n_atoms,
    conf_block_type_ind,
    n_atoms_total,
    n_atoms_for_conf,
    block_offset_for_conf,
    *,
    return_ideal_indices=False,
):
    """Construct a KinForest for a set of conformers by stringing
    together the kinforest data for individual conformers.
    The "block_ofset_for_conf" array is used to construct
    the "id" tensor in the KinForest, which maps to the atom
    indices; thus it should contain the atom-index offsets
    for the first atom in each rotamer in the coords tensor
    that will be used to construct the kinforest_coords tensor.
    """
    starts = numpy.cumsum(n_atoms_for_conf, dtype=numpy.int64) - n_atoms_for_conf
    source = numpy.repeat(
        conf_block_type_ind.astype(numpy.int64) * max_n_atoms - starts, n_atoms_for_conf
    )
    source += numpy.arange(n_atoms_total, dtype=numpy.int64)
    offsets_i32 = numpy.repeat(
        (starts + 1).astype(numpy.int32, copy=False), n_atoms_for_conf
    )
    fields = KINFOREST_FIELDS
    compact = numpy.empty((len(fields), n_atoms_total + 1), dtype=numpy.int32)
    compact[:, 0] = 0
    compact[0, 0] = -1
    if n_atoms_total:
        for i, name in enumerate(fields):
            dst = compact[i, 1:]
            numpy.take(getattr(metadata, name).reshape(-1), source, out=dst)
            if name == "id":
                if block_offset_for_conf is starts:
                    dst += offsets_i32 - 1
                else:
                    dst += numpy.repeat(
                        numpy.asarray(
                            block_offset_for_conf[: n_atoms_for_conf.shape[0]],
                            dtype=numpy.int32,
                        ),
                        n_atoms_for_conf,
                    )
            elif name != "doftype":
                dst += offsets_i32
        compact[2, starts[n_atoms_for_conf > 0] + 1] = 0
    return (compact, source) if return_ideal_indices else compact
