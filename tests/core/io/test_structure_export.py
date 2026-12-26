"""CIF numbering rules are independent of tensor storage."""

import warnings

import biotite.structure
import numpy
import pytest

from tmol_core.io.structure_export import _renumbered_for_cif


def _residues(ids, chains, ins=None):
    array = biotite.structure.AtomArray(len(ids))
    array.res_id = numpy.array(ids)
    array.chain_id = numpy.array(chains)
    array.res_name = numpy.array(["ALA"] * len(ids))
    array.atom_name = numpy.array(["CA"] * len(ids))
    if ins is not None:
        array.ins_code = numpy.array(ins)
    return array


def test_cif_export_keeps_numbering_it_can_carry():
    array = _residues(
        [-3, -2, 0, 5, 5, 6, 101], ["A"] * 7, ["", "", "", "", "A", "", ""]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _renumbered_for_cif(array) is array


def test_cif_export_shifts_a_chain_numbered_through_minus_one():
    array = _residues([-3, -1, 0, 1, 7], ["A", "A", "A", "A", "B"])
    with pytest.warns(UserWarning, match="chain A .* residue id of -1"):
        out = _renumbered_for_cif(array)
    assert out.res_id.tolist() == [1, 3, 4, 5, 7]


def test_cif_export_renumbers_a_chain_whose_numbering_decreases():
    array = _residues([10, 11, 11, 5, 3], ["A"] * 5, ["", "", "B", "", ""])
    with pytest.warns(UserWarning, match="chain A .* decreases"):
        out = _renumbered_for_cif(array)
    assert out.res_id.tolist() == [1, 2, 3, 4, 5]
    assert out.ins_code.tolist() == [""] * 5


def test_export_bond_order_mutation_row_order_and_duplicate_h_termini():
    """Exported bonds preserve block-by-block order, reflect mutations, and termini guard duplicate H."""
    from types import SimpleNamespace

    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.io.input_termini import _with_stated_termini
    from tmol_core.io.structure_export import _bonds_from_pose_stack

    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    ala = next(r for r in rts.residue_types if r.name == "ALA")
    n = ala.n_atoms
    names = [a.name for a in ala.atoms]
    structure = biotite.structure.AtomArray(2 * n)
    structure.atom_name = numpy.array(names + names)
    block_for_atom = numpy.array([0] * n + [1] * n, dtype=numpy.int64)

    up_idx = next(i for i, c in enumerate(ala.connections) if c.name == "up")
    down_idx = next(i for i, c in enumerate(ala.connections) if c.name == "down")
    irc = numpy.full((1, 2, len(ala.connections), 2), -1, dtype=numpy.int64)
    irc[0, 0, up_idx] = [1, down_idx]
    irc[0, 1, down_idx] = [0, up_idx]
    pose_stack = SimpleNamespace(
        block_type_ind64=numpy.array([[0, 0]], dtype=numpy.int64),
        inter_residue_connections64=irc,
        packed_block_types=SimpleNamespace(
            active_block_types=[ala], max_n_atoms=n, chem_db=chem_db
        ),
    )

    bonds1 = _bonds_from_pose_stack(pose_stack, structure, block_for_atom).as_array()
    # Peptide bond between block 0 C and block 1 N appears between block 0 and block 1 intra bonds.
    c0 = ala.atom_to_idx["C"]
    n1 = n + ala.atom_to_idx["N"]
    pep_rows = numpy.flatnonzero((bonds1[:, 0] == c0) & (bonds1[:, 1] == n1))
    assert pep_rows.tolist() == [len(bonds1) // 2]
    assert (bonds1[: pep_rows[0], :2] < n).all()
    assert (bonds1[pep_rows[0] + 1 :, :2] >= n).all()

    orig_orders = ala.io_bond_orders
    try:
        ala.io_bond_orders = tuple(
            (a, b, "TRIPLE") if {a, b} == {"C", "O"} else (a, b, o)
            for a, b, o in orig_orders
        )
        if not any({a, b} == {"C", "O"} for a, b, _ in orig_orders):
            ala.io_bond_orders = (*orig_orders, ("C", "O", "TRIPLE"))
        bonds2 = _bonds_from_pose_stack(
            pose_stack, structure, block_for_atom
        ).as_array()
    finally:
        ala.io_bond_orders = orig_orders
    assert int(biotite.structure.BondType.TRIPLE) not in bonds1[:, 2]
    assert int(biotite.structure.BondType.TRIPLE) in bonds2[:, 2]

    # Duplicate unbound hydrogen names attach only the selected (last) occurrence
    # and preserve first-occurrence atom-name iteration order.
    dup = biotite.structure.AtomArray(3)
    dup.chain_id = numpy.array(["A", "A", "A"])
    dup.res_id = numpy.array([1, 1, 1])
    dup.res_name = numpy.array(["ALA", "ALA", "ALA"])
    dup.atom_name = numpy.array(["CA", "HA", "HA"])
    dup.element = numpy.array(["C", "H", "H"])
    dup.coord = numpy.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=numpy.float32
    )
    dup.bonds = biotite.structure.BondList(3)
    out = _with_stated_termini(dup, chem_db)
    assert out.bonds.as_array().tolist() == [[0, 2, 1]]

    dup_ord = biotite.structure.AtomArray(5)
    dup_ord.chain_id = numpy.array(["A"] * 5)
    dup_ord.res_id = numpy.array([1] * 5)
    dup_ord.res_name = numpy.array(["ALA"] * 5)
    dup_ord.atom_name = numpy.array(["CA", "CB", "HB2", "HA", "HB2"])
    dup_ord.element = numpy.array(["C", "C", "H", "H", "H"])
    dup_ord.coord = numpy.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.5, 1.0, 0.0],
        ],
        dtype=numpy.float32,
    )
    dup_ord.bonds = biotite.structure.BondList(5)
    assert _with_stated_termini(dup_ord, chem_db).bonds.as_array().tolist() == [
        [1, 4, 1],
        [0, 3, 1],
    ]


def test_structure_export_bond_edge_cases_and_aromatic_matching():
    """Cover heterogeneous pose rejection, extra-bond fallback, and aromatic matching."""
    from types import SimpleNamespace

    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.io.structure_export import (
        _bonds_from_pose_stack,
        _has_perfect_matching,
        _solve_aromatic_charges,
    )

    chem_db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(chem_db)
    ala = next(r for r in rts.residue_types if r.name == "ALA")
    gly = next(r for r in rts.residue_types if r.name == "GLY")
    n = ala.n_atoms
    names = [a.name for a in ala.atoms]
    structure = biotite.structure.AtomArray(2 * n)
    structure.atom_name = numpy.array(names + names)
    block_for_atom = numpy.array([0] * n + [1] * n, dtype=numpy.int64)

    up_idx = next(i for i, c in enumerate(ala.connections) if c.name == "up")
    down_idx = next(i for i, c in enumerate(ala.connections) if c.name == "down")
    irc_diff = numpy.full((2, 2, len(ala.connections), 2), -1, dtype=numpy.int64)
    hetero_pose = SimpleNamespace(
        block_type_ind64=numpy.array([[0, 0], [0, 1]], dtype=numpy.int64),
        inter_residue_connections64=irc_diff,
        packed_block_types=SimpleNamespace(
            active_block_types=[ala, gly], max_n_atoms=n, chem_db=chem_db
        ),
    )
    with pytest.raises(ValueError, match="cannot share one bond table"):
        _bonds_from_pose_stack(hetero_pose, structure, block_for_atom)

    # Extra io_bond_orders outside bt.bonds exercises the has_any_extra fallback path,
    # including padding blocks, inter-residue connections, and filtered atoms.
    import copy

    irc = numpy.full((1, 3, len(ala.connections), 2), -1, dtype=numpy.int64)
    irc[0, 0, up_idx] = [1, down_idx]
    irc[0, 1, down_idx] = [0, up_idx]
    pose_base = SimpleNamespace(
        block_type_ind64=numpy.array([[0, 0, -1]], dtype=numpy.int64),
        inter_residue_connections64=irc,
        packed_block_types=SimpleNamespace(
            active_block_types=[ala], max_n_atoms=n, chem_db=chem_db
        ),
    )
    # Drop last atom of block 1 so missing-atom filtering is also exercised.
    sub_struct = structure[:-1]
    sub_blocks = block_for_atom[:-1]
    base_bonds = _bonds_from_pose_stack(pose_base, sub_struct, sub_blocks).as_array()

    ala_extra = copy.copy(ala)
    ala_extra.io_bond_orders = (
        *ala.io_bond_orders,
        ("N", "O", "DOUBLE"),
        ("N", "EXTRA", "DOUBLE"),
    )
    pose_extra = SimpleNamespace(
        block_type_ind64=numpy.array([[0, 0, -1]], dtype=numpy.int64),
        inter_residue_connections64=irc,
        packed_block_types=SimpleNamespace(
            active_block_types=[ala_extra], max_n_atoms=n, chem_db=chem_db
        ),
    )
    extra_bonds = _bonds_from_pose_stack(pose_extra, sub_struct, sub_blocks).as_array()
    single = int(biotite.structure.BondType.SINGLE)
    double = int(biotite.structure.BondType.DOUBLE)
    n_idx, c_idx, o_idx = (
        ala.atom_to_idx["N"],
        ala.atom_to_idx["C"],
        ala.atom_to_idx["O"],
    )
    base_set = {tuple(row) for row in base_bonds.tolist()}
    extra_set = {tuple(row) for row in extra_bonds.tolist()}
    assert (c_idx, n + n_idx, single) in base_set
    assert all(max(i, j) < 2 * n - 1 for i, j, _ in extra_set)
    assert extra_set == base_set | {
        (min(n_idx, o_idx), max(n_idx, o_idx), double),
        (n + min(n_idx, o_idx), n + max(n_idx, o_idx), double),
    }

    # _has_perfect_matching backtracking (unmatchable even graph & isolated node).
    assert not _has_perfect_matching({0, 1, 2, 3}, {0: {1}, 1: {0}, 2: set(), 3: set()})
    assert not _has_perfect_matching(
        {0, 1, 2, 3}, {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}}
    )
    assert _has_perfect_matching(
        {0, 1, 2, 3}, {0: {1, 2}, 1: {0, 3}, 2: {0, 3}, 3: {1, 2}}
    )

    # _solve_aromatic_charges handles unknown elements, explicit formal_charge,
    # and both anionic (-1) and cationic (+1) charge assignments.
    atypes = {
        "X_UNK": SimpleNamespace(element="XX"),
        "N_POS": SimpleNamespace(element="N"),
        "N_AR": SimpleNamespace(element="N"),
        "C_AR": SimpleNamespace(element="C"),
    }
    bt_explicit = SimpleNamespace(
        atoms=[
            SimpleNamespace(atom_type="X_UNK", formal_charge=None),
            SimpleNamespace(atom_type="N_POS", formal_charge=1),
            SimpleNamespace(atom_type="C_AR", formal_charge=None),
        ]
    )
    charges = [0, 0, 0]
    _solve_aromatic_charges(
        bt_explicit, atypes, {0: {1}, 1: {0, 2}, 2: {1}}, [0, 1, 2], charges
    )
    assert charges == [0, 0, 0]

    bt_pair = SimpleNamespace(
        atoms=[
            SimpleNamespace(atom_type="N_AR", formal_charge=None),
            SimpleNamespace(atom_type="C_AR", formal_charge=None),
        ]
    )
    charges_neg = [0, 0]
    _solve_aromatic_charges(bt_pair, atypes, {0: {1}, 1: {0}}, [1, 3], charges_neg)
    assert charges_neg == [-1, 0]

    charges_pos = [0, 0]
    _solve_aromatic_charges(bt_pair, atypes, {0: {1}, 1: {0}}, [2, 2], charges_pos)
    assert charges_pos == [1, 0]
