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
    n_intra_bonds = intra_res_bonds.shape[0]
    n_inter_bonds = ordered_connection_atoms.shape[0]
    n_all_bonds = n_intra_bonds + n_inter_bonds

    intra_list = intra_res_bonds.tolist()
    inter_list = ordered_connection_atoms.tolist()

    counts = [0] * n_atoms
    for u, _ in intra_list:
        counts[u] += 1
    for u in inter_list:
        counts[u] += 1

    starts = [0] * n_atoms
    ranges_list = [None] * n_atoms
    cur = 0
    for i in range(n_atoms):
        nxt = cur + counts[i]
        starts[i] = cur
        ranges_list[i] = (cur, nxt)
        cur = nxt

    bonds_list = [None] * n_all_bonds
    for u, v in intra_list:
        idx = starts[u]
        starts[u] = idx + 1
        bonds_list[idx] = (u, v, -1)
    for conn_i, u in enumerate(inter_list):
        idx = starts[u]
        starts[u] = idx + 1
        bonds_list[idx] = (u, -1, conn_i)

    bond_ranges = (
        numpy.array(ranges_list, dtype=int_dtype)
        if n_atoms > 0
        else numpy.empty((0, 2), dtype=int_dtype)
    )
    bonds = (
        numpy.array(bonds_list, dtype=int_dtype)
        if n_all_bonds > 0
        else numpy.empty((0, 3), dtype=int_dtype)
    )
    return bonds, bond_ranges
