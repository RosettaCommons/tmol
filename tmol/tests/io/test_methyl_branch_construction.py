"""Torch-specific block type annotation cache invalidation."""


def test_modified_native_atom_types_are_not_equivalent(
    fresh_default_packed_block_types,
):
    import attr
    from tmol.io.details._methyl_branch_construction import _methyl_type_tables

    pbt = fresh_default_packed_block_types
    original = _methyl_type_tables(pbt)[1].clone()
    changed = []
    for i, bt in enumerate(pbt.active_block_types):
        if original[i] != 0:
            name = "CG1" if bt.base_name == "VAL" else "CD1"
            atoms = tuple(
                attr.evolve(a, atom_type="CH2") if a.name == name else a
                for a in bt.atoms
            )
            pbt.active_block_types[i] = attr.evolve(bt, atoms=atoms)
            changed.append(i)
    assert changed
    del pbt._methyl_type_tables
    assert not bool(_methyl_type_tables(pbt)[1][changed].any())
