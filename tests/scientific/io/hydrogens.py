import numpy

from tmol_core.runtime import to_numpy


def hydrogen_mask(pose):
    """Hydrogens in the same order as the pose's real atoms."""
    pbt = pose.packed_block_types
    types = to_numpy(pose.block_type_ind)
    counts, mask = to_numpy(pbt.n_atoms), to_numpy(pbt.atom_is_hydrogen)
    return numpy.concatenate([mask[t, : counts[t]] for t in types[types >= 0]]).astype(
        bool
    )


def hydrogens_on(pose, chain, number):
    """Block type, class and {heavy atom: hydrogens} of residue ``chain`` ``number``."""
    info, pbt = pose.pdb_info, pose.packed_block_types
    block = next(
        b
        for b in range(pose.max_n_blocks)
        if (str(info.chain_labels[0, b]), int(info.residue_labels[0, b]))
        == (chain, number)
    )
    index = int(pose.block_type_ind[0, block])
    bt, is_h = pbt.active_block_types[index], pbt.atom_is_hydrogen[index].tolist()
    got = {a.name: 0 for a, h in zip(bt.atoms, is_h) if not h}
    for a, b in numpy.asarray(bt.bond_indices).reshape(-1, 2):
        if is_h[b] and not is_h[a]:
            got[bt.atoms[a].name] += 1
    return bt.name, bt.io_equiv_class, got


def his68_as_his_d(biotite_1ubq):
    """1UBQ with His68 given as the other tautomer, which optH turns back."""
    structure = biotite_1ubq.copy()
    his = structure.res_name == "HIS"

    def at(name):
        return structure.coord[his & (structure.atom_name == name)][0]

    # HE2 becomes HD1, on ND1 and pointing out of the ring
    nd1 = at("ND1")
    out = (nd1 - at("CG")) + (nd1 - at("CE1"))
    he2 = his & (structure.atom_name == "HE2")
    structure.atom_name[he2] = "HD1"
    structure.coord[he2] = nd1 + 1.01 * out / numpy.linalg.norm(out)
    return structure
