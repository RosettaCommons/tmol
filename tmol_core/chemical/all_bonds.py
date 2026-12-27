import numpy

from typing import Tuple


def _bonds_and_bond_ranges(
    n_atoms: int,
    intra_res_bonds: numpy.ndarray,
    ordered_connection_atoms: numpy.ndarray,
) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Concatenate the set of intra- and inter-block bonds

    The intra-block bonds should list each bond twice, once for each of the
    two atoms it connects. The ordered-connection-atoms array lists the atom
    on this block that connects to another block such that the ith position
    in this array represents the ith inter-block connection; the cases when
    a single atom serves as a connection point to multiple other blocks
    (as might happen with metal ions) is handled correctly.

    This function returns a pair of arrays. The first array lists each bond
    as a tuple of (atom-ind, (other-atom)) where "other-atom" is similar to
    an unresolved-atom-id: it is itself a 2-tuple where if the indicated atom
    is a member of this block, then the first value in the tuple is a
    non-negative integer index of that atom, and if not, then the sentinel
    value of -1; if the atom is not a member of this block, then the second
    value in the tuple is the non-negative connection id, which can then
    be used to look up which other block, and which connection on that block
    is this block connected to in the PoseStack's data. The second array gives
    for each atom on this block the start and end indices of its bonds in
    the first array (all bonds in the first array for a single atom are
    contiguous).
    """

    int_dtype = intra_res_bonds.dtype
    n_intra = intra_res_bonds.shape[0]
    n_inter = ordered_connection_atoms.shape[0]
    n_all = n_intra + n_inter
    if n_all == 0:
        return (
            numpy.empty((0, 3), dtype=int_dtype),
            numpy.zeros((n_atoms, 2), dtype=int_dtype),
        )

    u = (
        numpy.concatenate((intra_res_bonds[:, 0], ordered_connection_atoms))
        if n_inter
        else intra_res_bonds[:, 0]
    )
    bonds = numpy.empty((n_all, 3), dtype=int_dtype)
    if n_intra:
        bonds[:n_intra, :2] = intra_res_bonds
        bonds[:n_intra, 2] = -1
    if n_inter:
        bonds[n_intra:, 0] = ordered_connection_atoms
        bonds[n_intra:, 1] = -1
        bonds[n_intra:, 2] = numpy.arange(n_inter, dtype=int_dtype)
    bonds = bonds[numpy.argsort(u, kind="stable")]

    counts = numpy.bincount(u, minlength=n_atoms).astype(int_dtype, copy=False)
    ends = numpy.cumsum(counts, dtype=int_dtype)
    bond_ranges = numpy.empty((n_atoms, 2), dtype=int_dtype)
    bond_ranges[:, 0] = ends - counts
    bond_ranges[:, 1] = ends
    return bonds, bond_ranges
