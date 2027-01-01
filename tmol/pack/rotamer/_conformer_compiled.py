from tmol._load_ext import _load_bridge


def copy_mainchain_dofs(*args):
    _load_bridge().conformer_inplace(0, args[9], [args[8], *args[:8]], int(args[10]), 0)


def assign_chi_dofs(types, off, conf, atoms, chi, kin_idx, ring_corr, dofs):
    _load_bridge().conformer_inplace(
        1, dofs, [chi, types, off, conf, atoms, kin_idx, ring_corr], 0, 0
    )


def copy_conformer_rows(src_off, dst_off, packed_off, src, dst, n_rows, root_shift):
    _load_bridge().conformer_inplace(
        2, dst, [src, src_off, dst_off, packed_off], int(n_rows), int(root_shift)
    )


def correct_chi_dofs(types, off, conf, atoms, chi, coords, chi_atoms, kin_idx, dofs):
    _load_bridge().conformer_inplace(
        3, dofs, [chi, coords, types, off, conf, atoms, chi_atoms, kin_idx], 0, 0
    )


def conformer_row_indices(source, target, packed, n_rows, shift):
    return _load_bridge().conformer_op(
        0, [source, target, packed], int(n_rows), int(shift), False
    )[0]


def chi_dof_indices(types, offsets, conformers, atoms, kinematic_index, width):
    return _load_bridge().conformer_op(
        1, [types, offsets, conformers, atoms, kinematic_index], int(width), 0, False
    )[0]


def mainchain_row_indices(inputs, sampler):
    return _load_bridge().conformer_op(2, list(inputs), int(sampler), 0, False)[0]


def mainchain_dof_indices(inputs, sampler):
    return _load_bridge().conformer_op(3, list(inputs), int(sampler), 0, False)[0]


def chi_correction_indices(inputs):
    return _load_bridge().conformer_op(4, list(inputs), 0, 0, False)[0]


def chi_correction_derivatives(indices, coords, weights, direction, second):
    return tuple(
        _load_bridge().conformer_op(
            5, [indices, coords, weights, direction], 0, 0, bool(second)
        )
    )
