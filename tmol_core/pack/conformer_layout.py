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


def _gather_segments(table, types, starts, lengths):
    """Gather variable-length runs directly from the padded per-type table."""
    offsets = numpy.cumsum(lengths, dtype=numpy.int64) - lengths
    source = types.astype(numpy.int64) * table.shape[1] + starts - offsets
    indices = numpy.repeat(source, lengths)
    indices += numpy.arange(indices.size)
    return table.reshape(-1)[indices], offsets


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
    for gen in range(len(generations) - 1):
        starts = bounds[:, gen]
        n_nodes, n_scans = (bounds[:, gen + 1] - starts).T
        local, offsets = _gather_segments(metadata.nodes, types, starts[:, 0], n_nodes)
        first, last = generations[gen : gen + 2, 0]
        numpy.add(
            local,
            numpy.repeat(n_atoms_offset_for_conf, n_nodes),
            out=local,
            where=local != 0,
        )
        nodes[first:last] = local
        local, _ = _gather_segments(metadata.scans, types, starts[:, 1], n_scans)
        first, last = generations[gen : gen + 2, 1]
        scans[first:last] = local + numpy.repeat(offsets, n_scans)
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
    source += numpy.arange(n_atoms_total)
    offsets = numpy.repeat(starts + 1, n_atoms_for_conf)
    fields = KINFOREST_FIELDS
    compact = numpy.zeros((len(fields), n_atoms_total + 1), dtype=numpy.int32)
    for i, name in enumerate(fields):
        compact[i, 1:] = getattr(metadata, name).reshape(-1)[source]
        if name == "id":
            compact[i, 1:] += numpy.repeat(
                block_offset_for_conf[: n_atoms_for_conf.shape[0]], n_atoms_for_conf
            )
        elif name != "doftype":
            compact[i, 1:] += offsets
    compact[0, 0] = -1
    compact[2, starts[n_atoms_for_conf > 0] + 1] = 0
    return (compact, source) if return_ideal_indices else compact
