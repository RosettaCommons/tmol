"""Bonded torsion paths and ownership shared by the scoring terms."""

import numpy


def proper_torsions(neighbors):
    """Enumerate four distinct bonded atoms once, preserving neighbor order."""
    return [
        (i, j, k, last)
        for i, adjacent in neighbors.items()
        for j in adjacent
        for k in neighbors[j]
        if i != k
        for last in neighbors[k]
        if j != last and i < last
    ]


def rosetta_atom_mask(block_types, rosetta_typed):
    """Physical atom ownership in native palette order, with zero padding."""
    width = max((bt.n_atoms for bt in block_types), default=0)
    mask = numpy.zeros((len(block_types), max(width, 1)), dtype=numpy.int32)
    for i, block in enumerate(block_types):
        for j, atom in enumerate(block.atoms):
            mask[i, j] = atom.atom_type in rosetta_typed
    return mask


def _omega_connection(block_type):
    """The connection whose bond this block type's omega spans, or -1.

    A residue that names no reference reads no tables and so scores no omega;
    another term that would otherwise constrain the same rotation reads this to
    stay off it.
    """
    if block_type.rama_reference is None:
        return -1
    torsion = block_type.torsion_to_uaids.get("omega")
    if torsion is None:
        return -1
    # omega's third atom sits across the connection whose bond it turns about
    atom_index, connection, _offset = torsion[2]
    return connection if atom_index < 0 else -1
