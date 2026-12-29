"""CIF numbering rules are independent of tensor storage."""

import warnings

import biotite.structure
import numpy
import pytest

from tmol_core.io.structure_export import _renumbered_for_cif


def _residues(ids, chains, ins=None):
    arr = biotite.structure.AtomArray(len(ids))
    arr.res_id, arr.chain_id = numpy.array(ids), numpy.array(chains)
    arr.res_name = numpy.array(["ALA"] * len(ids))
    arr.atom_name = numpy.array(["CA"] * len(ids))
    if ins is not None:
        arr.ins_code = numpy.array(ins)
    return arr


def _ala_dimer_setup():
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.chemical.restypes import ResidueTypeSet

    chem_db = default_patched_chemical_database()
    by_name = {r.name: r for r in ResidueTypeSet.from_database(chem_db).residue_types}
    ala, gly = by_name["ALA"], by_name["GLY"]
    n, names = ala.n_atoms, [a.name for a in ala.atoms]
    s = biotite.structure.AtomArray(2 * n)
    s.atom_name = numpy.array(names + names)
    blk = numpy.array([0] * n + [1] * n, dtype=numpy.int64)
    conn = {c.name: i for i, c in enumerate(ala.connections)}
    return chem_db, ala, gly, s, blk, conn["up"], conn["down"]


def _linked_irc(n_blocks, n_conn, up, down):
    irc = numpy.full((1, n_blocks, n_conn, 2), -1, dtype=numpy.int64)
    irc[0, 0, up], irc[0, 1, down] = [1, down], [0, up]
    return irc


def _make_pose(bt_ind, irc, types, max_n, chem_db):
    from types import SimpleNamespace

    pbt = SimpleNamespace(active_block_types=types, max_n_atoms=max_n, chem_db=chem_db)
    return SimpleNamespace(
        block_type_ind64=numpy.array(bt_ind, dtype=numpy.int64),
        inter_residue_connections64=irc,
        packed_block_types=pbt,
    )


def _dup_atoms(names, elems, coords):
    n = len(names)
    arr = biotite.structure.AtomArray(n)
    arr.chain_id, arr.res_id = numpy.array(["A"] * n), numpy.array([1] * n)
    arr.res_name = numpy.array(["ALA"] * n)
    arr.atom_name, arr.element = numpy.array(names), numpy.array(elems)
    arr.coord = numpy.array(coords, dtype=numpy.float32)
    arr.bonds = biotite.structure.BondList(n)
    return arr


def test_cif_export_keeps_numbering_it_can_carry():
    arr = _residues([-3, -2, 0, 5, 5, 6, 101], ["A"] * 7, ["", "", "", "", "A", "", ""])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _renumbered_for_cif(arr) is arr


def test_cif_export_shifts_a_chain_numbered_through_minus_one():
    arr = _residues([-3, -1, 0, 1, 7], ["A", "A", "A", "A", "B"])
    with pytest.warns(UserWarning, match="chain A .* residue id of -1"):
        out = _renumbered_for_cif(arr)
    assert out.res_id.tolist() == [1, 3, 4, 5, 7]


def test_cif_export_renumbers_a_chain_whose_numbering_decreases():
    arr = _residues([10, 11, 11, 5, 3], ["A"] * 5, ["", "", "B", "", ""])
    with pytest.warns(UserWarning, match="chain A .* decreases"):
        out = _renumbered_for_cif(arr)
    assert out.res_id.tolist() == [1, 2, 3, 4, 5]
    assert out.ins_code.tolist() == [""] * 5


def test_export_bond_order_mutation_row_order_and_duplicate_h_termini():
    """Exported bonds preserve block-by-block order, reflect mutations, and termini guard duplicate H."""
    from tmol_core.io.input_termini import _with_stated_termini
    from tmol_core.io.structure_export import _bonds_from_pose_stack

    chem_db, ala, _, s, blk, up, down = _ala_dimer_setup()
    n = ala.n_atoms
    pose = _make_pose(
        [[0, 0]], _linked_irc(2, len(ala.connections), up, down), [ala], n, chem_db
    )

    b1 = _bonds_from_pose_stack(pose, s, blk).as_array()
    # Peptide bond between block 0 C and block 1 N sits between intra-block bonds.
    c0, n1 = ala.atom_to_idx["C"], n + ala.atom_to_idx["N"]
    pep = numpy.flatnonzero((b1[:, 0] == c0) & (b1[:, 1] == n1))
    assert pep.tolist() == [len(b1) // 2]
    assert (b1[: pep[0], :2] < n).all() and (b1[pep[0] + 1 :, :2] >= n).all()

    orig = ala.io_bond_orders
    try:
        ala.io_bond_orders = tuple(
            (a, b, "TRIPLE") if {a, b} == {"C", "O"} else (a, b, o) for a, b, o in orig
        )
        if not any({a, b} == {"C", "O"} for a, b, _ in orig):
            ala.io_bond_orders = (*orig, ("C", "O", "TRIPLE"))
        b2 = _bonds_from_pose_stack(pose, s, blk).as_array()
    finally:
        ala.io_bond_orders = orig
    triple = int(biotite.structure.BondType.TRIPLE)
    assert triple not in b1[:, 2] and triple in b2[:, 2]

    # Duplicate unbound H names attach only the last occurrence in first-occurrence order.
    dup = _dup_atoms(
        ["CA", "HA", "HA"], ["C", "H", "H"], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    )
    assert _with_stated_termini(dup, chem_db).bonds.as_array().tolist() == [[0, 2, 1]]

    dup_ord = _dup_atoms(
        ["CA", "CB", "HB2", "HA", "HB2"],
        ["C", "C", "H", "H", "H"],
        [[0, 0, 0], [1.5, 0, 0], [2.5, 0, 0], [0, 1, 0], [1.5, 1, 0]],
    )
    assert _with_stated_termini(dup_ord, chem_db).bonds.as_array().tolist() == [
        [1, 4, 1],
        [0, 3, 1],
    ]


def test_structure_export_bond_edge_cases_and_aromatic_matching():
    """Cover heterogeneous pose rejection, extra-bond fallback, and aromatic matching."""
    import copy
    from types import SimpleNamespace

    from tmol_core.io.structure_export import (
        _bonds_from_pose_stack,
        _has_perfect_matching,
        _solve_aromatic_charges,
    )

    chem_db, ala, gly, s, blk, up, down = _ala_dimer_setup()
    n = ala.n_atoms
    irc_diff = numpy.full((2, 2, len(ala.connections), 2), -1, dtype=numpy.int64)
    hetero = _make_pose([[0, 0], [0, 1]], irc_diff, [ala, gly], n, chem_db)
    with pytest.raises(ValueError, match="cannot share one bond table"):
        _bonds_from_pose_stack(hetero, s, blk)

    # Extra io_bond_orders outside bt.bonds exercises the has_any_extra fallback path,
    # including padding blocks, inter-residue connections, and filtered atoms.
    irc = _linked_irc(3, len(ala.connections), up, down)
    sub_s, sub_b = s[:-1], blk[:-1]
    base_set = {
        tuple(r)
        for r in _bonds_from_pose_stack(
            _make_pose([[0, 0, -1]], irc, [ala], n, chem_db), sub_s, sub_b
        )
        .as_array()
        .tolist()
    }
    ala_ex = copy.copy(ala)
    ala_ex.io_bond_orders = (
        *ala.io_bond_orders,
        ("N", "O", "DOUBLE"),
        ("N", "EXTRA", "DOUBLE"),
    )
    extra_set = {
        tuple(r)
        for r in _bonds_from_pose_stack(
            _make_pose([[0, 0, -1]], irc, [ala_ex], n, chem_db), sub_s, sub_b
        )
        .as_array()
        .tolist()
    }

    single = int(biotite.structure.BondType.SINGLE)
    double = int(biotite.structure.BondType.DOUBLE)
    ni, ci, oi = (ala.atom_to_idx[k] for k in ("N", "C", "O"))
    assert (ci, n + ni, single) in base_set
    assert all(max(i, j) < 2 * n - 1 for i, j, _ in extra_set)
    lo, hi = min(ni, oi), max(ni, oi)
    assert extra_set == base_set | {(lo, hi, double), (n + lo, n + hi, double)}

    # _has_perfect_matching backtracking (unmatchable even graph & isolated node).
    assert not _has_perfect_matching({0, 1, 2, 3}, {0: {1}, 1: {0}, 2: set(), 3: set()})
    assert not _has_perfect_matching(
        {0, 1, 2, 3}, {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}}
    )
    assert _has_perfect_matching(
        {0, 1, 2, 3}, {0: {1, 2}, 1: {0, 3}, 2: {0, 3}, 3: {1, 2}}
    )

    # _solve_aromatic_charges: unknown elements, explicit formal_charge, +/-1 charges.
    atypes = {
        k: SimpleNamespace(element=v)
        for k, v in (("X_UNK", "XX"), ("N_POS", "N"), ("N_AR", "N"), ("C_AR", "C"))
    }

    def mk_bt(*specs):
        return SimpleNamespace(
            atoms=[SimpleNamespace(atom_type=t, formal_charge=q) for t, q in specs]
        )

    q3 = [0, 0, 0]
    bt_exp = mk_bt(("X_UNK", None), ("N_POS", 1), ("C_AR", None))
    _solve_aromatic_charges(bt_exp, atypes, {0: {1}, 1: {0, 2}, 2: {1}}, [0, 1, 2], q3)
    assert q3 == [0, 0, 0]

    bt_pair = mk_bt(("N_AR", None), ("C_AR", None))
    for degs, exp in (([1, 3], [-1, 0]), ([2, 2], [1, 0])):
        q2 = [0, 0]
        _solve_aromatic_charges(bt_pair, atypes, {0: {1}, 1: {0}}, degs, q2)
        assert q2 == exp
