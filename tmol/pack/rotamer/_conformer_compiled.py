from tmol._load_ext import _load_bridge

_bridge = _load_bridge()


def copy_mainchain_dofs(
    source_types,
    source_offsets,
    target_types,
    target_offsets,
    source_fingerprint,
    source_atoms,
    target_atoms,
    kinematic_index,
    source_dofs,
    target_dofs,
    sampler,
):
    _bridge.conformer_inplace(
        0,
        target_dofs,
        [
            source_dofs,
            source_types,
            source_offsets,
            target_types,
            target_offsets,
            source_fingerprint,
            source_atoms,
            target_atoms,
            kinematic_index,
        ],
        int(sampler),
        0,
    )


def assign_chi_dofs(
    types, offsets, conformers, atoms, chi, kinematic_index, ring_corrections, dofs
):
    _bridge.conformer_inplace(
        1,
        dofs,
        [chi, types, offsets, conformers, atoms, kinematic_index, ring_corrections],
        0,
        0,
    )


def copy_conformer_rows(
    source_offsets,
    target_offsets,
    packed_offsets,
    source_values,
    target_values,
    n_rows,
    root_shift,
):
    _bridge.conformer_inplace(
        2,
        target_values,
        [source_values, source_offsets, target_offsets, packed_offsets],
        int(n_rows),
        int(root_shift),
    )


def correct_chi_dofs(
    types,
    offsets,
    conformers,
    atoms,
    chi,
    trial_coords,
    chi_atoms,
    kinematic_index,
    dofs,
):
    _bridge.conformer_inplace(
        3,
        dofs,
        [
            chi,
            trial_coords,
            types,
            offsets,
            conformers,
            atoms,
            chi_atoms,
            kinematic_index,
        ],
        0,
        0,
    )


def conformer_row_indices(source, target, packed, n_rows, shift):
    return _bridge.conformer_op(
        0, [source, target, packed], int(n_rows), int(shift), False
    )[0]


def chi_dof_indices(types, offsets, conformers, atoms, kinematic_index, width):
    return _bridge.conformer_op(
        1, [types, offsets, conformers, atoms, kinematic_index], int(width), 0, False
    )[0]


def mainchain_row_indices(inputs, sampler):
    return _bridge.conformer_op(2, list(inputs), int(sampler), 0, False)[0]


def mainchain_dof_indices(inputs, sampler):
    return _bridge.conformer_op(3, list(inputs), int(sampler), 0, False)[0]


def chi_correction_indices(inputs):
    return _bridge.conformer_op(4, list(inputs), 0, 0, False)[0]


def chi_correction_derivatives(indices, coords, weights, direction, second):
    return tuple(
        _bridge.conformer_op(
            5, [indices, coords, weights, direction], 0, 0, bool(second)
        )
    )
