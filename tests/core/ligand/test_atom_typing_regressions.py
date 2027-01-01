"""Regression tests for ligand atom typing and bond-order correction helpers."""

import math

import pytest
from rdkit import Chem

from tmol_core.ligand._atom_typing import (
    HYB_AROMATIC,
    HYB_SP2,
    AtomTypeAssignment,
    _assign_tmol_atom_types,
    _build_rosetta_typing_state,
    _classify_N,
    _classify_N_sp2,
    _classify_O,
    _classify_P,
    _classify_S,
    _correct_amide_bond_orders,
    _correct_conjugated_single_bond_orders,
    _correct_ring_nitrogen,
    _get_hyb,
    _modify_polar_c,
    _sanitize_tolerant,
)
from tmol_core.ligand._residue_builder import _build_residue_type


def _rw_mol(atomic_nums, bonds, subtypes=(), formal_charges=()):
    rw = Chem.RWMol()
    for z in atomic_nums:
        rw.AddAtom(Chem.Atom(z))
    for i, j, btype in bonds:
        rw.AddBond(i, j, btype)
    mol = rw.GetMol()
    for idx, sub in subtypes:
        mol.GetAtomWithIdx(idx).SetProp("_tmol_source_subtype", sub)
    for idx, charge in formal_charges:
        mol.GetAtomWithIdx(idx).SetFormalCharge(charge)
    return mol


def _first_atom(mol, atomic_num: int, degree: int | None = None):
    return next(
        a
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == atomic_num
        and (degree is None or a.GetDegree() == degree)
    )


def _set_heptagon_conformer(mol, z0: float):
    conf = Chem.Conformer(mol.GetNumAtoms())
    n = mol.GetNumAtoms()
    for i in range(n):
        angle = 2.0 * math.pi * i / n
        conf.SetAtomPosition(
            i,
            (
                1.5 * float(math.cos(angle)),
                1.5 * float(math.sin(angle)),
                z0 if i == 0 else 0.0,
            ),
        )
    mol.RemoveAllConformers()
    mol.AddConformer(conf)


def test_get_hyb_distinguishes_ar_vs_aro_subtypes() -> None:
    """The 'ar' and 'aro' source subtypes map to distinct hybridizations."""
    mol = Chem.MolFromSmiles("N")
    atom = mol.GetAtomWithIdx(0)

    atom.SetProp("_tmol_source_subtype", "ar")
    assert _get_hyb(atom) == HYB_AROMATIC

    atom.SetProp("_tmol_source_subtype", "aro")
    assert _get_hyb(atom) == HYB_SP2


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("Nc1ccccc1", HYB_SP2),
        ("CNc1ccccc1", 3),
    ],
)
def test_get_hyb_nh_subtypes(smiles, expected) -> None:
    """Source subtype 'nh' maps to the expected hybridization."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    atom = _first_atom(mol, 7)
    atom.SetProp("_tmol_source_subtype", "nh")
    assert _get_hyb(atom, _build_rosetta_typing_state(mol)) == expected


def test_ring_nitrogen_and_sp2_and_typing_state() -> None:
    """Ring-nitrogen correction, aromatic sp2 N, and strained/aromatic state flags."""
    mol = Chem.MolFromSmiles("N1=NC=CC=C1")
    n_idx = _first_atom(mol, 7, degree=2).GetIdx()
    corrected = _correct_ring_nitrogen(
        [AtomTypeAssignment("N1", "NG2", "N", n_idx)],
        mol,
        _build_rosetta_typing_state(mol),
    )
    assert corrected[0].atom_type == "Nim"

    pyr = Chem.MolFromSmiles("n1ccccc1")
    pyr_state = _build_rosetta_typing_state(pyr)
    assert len(pyr_state.atms_aro) == 6
    assert _classify_N_sp2(pyr.GetAtomWithIdx(0), nC=2, nH=0, state=pyr_state) == "Nim"
    assert (
        len(_build_rosetta_typing_state(Chem.MolFromSmiles("C1CC1")).atms_strained) == 3
    )


@pytest.mark.parametrize(
    ("smiles", "add_hs", "degree", "subtype", "expected"),
    [
        ("NC=O", False, None, "am", "Nad3"),
        ("CN(C)C=O", False, None, "am", "Nad3"),
        ("CN1N=CC=CC1", False, 3, "pl3", "Nad3"),
        ("CN1N=CC=CC1", False, 3, "2", "Nad3"),
        ("CN1N=CC=CC1", False, 3, "ar", "Nad3"),
        ("C[NH2+]C", True, None, "pl3", "Nam2"),
        ("C[NH+](C)C=O", True, None, "am", "Nam2"),
    ],
)
def test_classify_n_smiles_cases(smiles, add_hs, degree, subtype, expected) -> None:
    """Amide, tertiary ring hetero, and protonated nitrogens classify as expected."""
    mol = Chem.MolFromSmiles(smiles)
    if add_hs:
        mol = Chem.AddHs(mol)
    atom = _first_atom(mol, 7, degree=degree)
    atom.SetProp("_tmol_source_subtype", subtype)
    assert _classify_N(atom, mol, _build_rosetta_typing_state(mol)) == expected


@pytest.mark.parametrize(
    ("atomic_nums", "bonds", "subtypes", "charges", "check_not_aro", "expected"),
    [
        # Hetero N accepts an sp2 oxygen neighbor lacking a double bond.
        (
            (7, 6, 8, 6, 8, 1),
            (
                (0, 1, Chem.BondType.SINGLE),
                (1, 2, Chem.BondType.SINGLE),
                (1, 3, Chem.BondType.DOUBLE),
                (0, 4, Chem.BondType.SINGLE),
                (0, 5, Chem.BondType.SINGLE),
            ),
            ((0, "pl3"), (1, "2"), (2, "2"), (3, "2"), (4, "3")),
            (),
            False,
            "Nad",
        ),
        # Non-aromatic sp2 N-H maps to NG21 rather than Nin.
        (
            (7, 6, 6, 6, 1),
            (
                (0, 1, Chem.BondType.SINGLE),
                (0, 2, Chem.BondType.SINGLE),
                (0, 4, Chem.BondType.SINGLE),
                (1, 3, Chem.BondType.DOUBLE),
            ),
            ((0, "pl3"), (1, "2"), (2, "3"), (3, "2")),
            (),
            True,
            "NG21",
        ),
        # Non-aromatic tertiary N.2 in 6-ring with exocyclic N neighbor maps to Nad3.
        (
            (7, 6, 6, 6, 6, 6, 7),
            (
                (0, 1, Chem.BondType.SINGLE),
                (1, 2, Chem.BondType.DOUBLE),
                (2, 3, Chem.BondType.SINGLE),
                (3, 4, Chem.BondType.DOUBLE),
                (4, 5, Chem.BondType.SINGLE),
                (5, 0, Chem.BondType.DOUBLE),
                (0, 6, Chem.BondType.SINGLE),
            ),
            ((0, "2"), (6, "pl3"), (1, "2"), (2, "2"), (3, "2"), (4, "2"), (5, "2")),
            (),
            True,
            "Nad3",
        ),
        # Protonated N.2 with N neighbor maps to Nam2.
        (
            (7, 6, 6, 7, 1),
            (
                (0, 1, Chem.BondType.SINGLE),
                (0, 2, Chem.BondType.SINGLE),
                (0, 3, Chem.BondType.SINGLE),
                (0, 4, Chem.BondType.SINGLE),
            ),
            ((0, "2"), (1, "3"), (2, "3"), (3, "2")),
            (),
            False,
            "Nam2",
        ),
        # Formally charged protonated N.2 maps to Nam2.
        (
            (7, 6, 6, 6, 1),
            (
                (0, 1, Chem.BondType.SINGLE),
                (0, 2, Chem.BondType.SINGLE),
                (0, 3, Chem.BondType.SINGLE),
                (0, 4, Chem.BondType.SINGLE),
            ),
            ((0, "2"),),
            ((0, 1),),
            False,
            "Nam2",
        ),
    ],
    ids=[
        "sp2-o-neighbor-no-double",
        "nonaromatic-sp2-nh",
        "nonaromatic-tertiary-n2-ring",
        "protonated-n2-n-neighbor",
        "protonated-n2-formal-charge",
    ],
)
def test_classify_n_handbuilt_graph_cases(
    atomic_nums, bonds, subtypes, charges, check_not_aro, expected
) -> None:
    """Explicit-graph nitrogen classification edge cases."""
    mol = _rw_mol(atomic_nums, bonds, subtypes, charges)
    state = _build_rosetta_typing_state(mol)
    if check_not_aro:
        assert 0 not in state.atms_aro
    assert _classify_N(mol.GetAtomWithIdx(0), mol, state) == expected


@pytest.mark.parametrize(
    ("smiles", "subtype", "expected", "expected_aro"),
    [
        ("C=NO", "2", ("eq", "Ont"), None),
        ("CNO", "2", ("ne", "OG31"), None),
        ("NOC(=N)N", "2", ("eq", "OG2"), None),
        ("O1C=CC=C1", "3", ("eq", "Ofu"), True),
        ("O1CC=CC1", "3", ("eq", "Oet"), False),
        ("O1CC=CCC1", "3", ("eq", "Oet"), False),
    ],
)
def test_classify_o_cases(smiles, subtype, expected, expected_aro) -> None:
    """O.2 oxime/first-bond rules and O.3 ring aromaticity exceptions."""
    mol = Chem.MolFromSmiles(smiles)
    o_atom = _first_atom(mol, 8)
    o_atom.SetProp("_tmol_source_subtype", subtype)
    state = _build_rosetta_typing_state(mol)
    if expected_aro is not None:
        assert (o_atom.GetIdx() in state.atms_aro) is expected_aro
    got = _classify_O(o_atom, mol, state)
    op, target = expected
    assert (got == target) if op == "eq" else (got != target)


def test_p_and_s_follow_hyb5_classification() -> None:
    """Phosphorus and sulfur classify by hybridization across subtypes."""
    for smiles, z, degree, subtype, fn, expected in (
        ("P", 15, None, "o2", _classify_P, {"PG5"}),
        ("CS(=O)(=O)C", 16, None, "o2", _classify_S, {"SG5"}),
        ("CSC", 16, None, "3", _classify_S, {"Ssl"}),
        ("CSSC", 16, 2, None, _classify_S, {"Ssl", "SR"}),
    ):
        mol = Chem.MolFromSmiles(smiles)
        atom = _first_atom(mol, z, degree=degree)
        if subtype is not None:
            atom.SetProp("_tmol_source_subtype", subtype)
        assert fn(atom, mol, _build_rosetta_typing_state(mol)) in expected


def test_amide_bond_correction_and_modify_polar_c() -> None:
    """Amide Nad-CDp promotes to double and polar carbonyl C promotes to CDp."""
    mol = Chem.MolFromSmiles("NC(=O)C")
    n_idx = _first_atom(mol, 7).GetIdx()
    o_idx = _first_atom(mol, 8).GetIdx()
    c_idx = next(
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6
        and any(
            b.GetOtherAtom(a).GetAtomicNum() == 8 and b.GetBondTypeAsDouble() == 2.0
            for b in a.GetBonds()
        )
    )
    c2_idx = next(
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetIdx() != c_idx
    )

    out = _modify_polar_c(
        [
            AtomTypeAssignment("C1", "CD", "C", c_idx),
            AtomTypeAssignment("N1", "Nad", "N", n_idx),
            AtomTypeAssignment("O1", "Oal", "O", o_idx),
            AtomTypeAssignment("C2", "CS3", "C", c2_idx),
        ],
        mol,
    )
    assert {a.index: a.atom_type for a in out}[c_idx] == "CDp"

    bond = mol.GetBondBetweenAtoms(n_idx, c_idx)
    assert bond.GetBondType() == Chem.BondType.SINGLE
    _correct_amide_bond_orders(
        [
            AtomTypeAssignment("N1", "Nad", "N", n_idx),
            AtomTypeAssignment("C1", "CDp", "C", c_idx),
        ],
        mol,
    )
    assert bond.GetBondType() == Chem.BondType.DOUBLE


def test_long_ring_aromatic_planarity_gate() -> None:
    """Large rings count as aromatic only when sufficiently planar."""
    mol = Chem.MolFromSmiles("C1CCCCCC1")
    _set_heptagon_conformer(mol, z0=0.0)
    assert len(_build_rosetta_typing_state(mol).atms_aro) == 7

    mol2 = Chem.Mol(mol)
    _set_heptagon_conformer(mol2, z0=0.8)
    assert len(_build_rosetta_typing_state(mol2).atms_aro) == 0


@pytest.mark.parametrize(
    "twisted_coords", [False, True], ids=["no-conformer", "non-planar"]
)
def test_conjugated_single_bond_promotion_and_biaryl_skip(twisted_coords) -> None:
    """Conjugating classes promote N-N regardless of conformer planarity; biaryl pivot stays single."""
    mol = Chem.MolFromSmiles("NNC=C")
    if twisted_coords:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for idx, xyz in enumerate(
            ((0.0, 0.0, 0.0), (1.3, 0.0, 0.0), (2.0, 1.2, 0.0), (3.2, 1.4, 1.5))
        ):
            conf.SetAtomPosition(idx, xyz)
        mol.RemoveAllConformers()
        mol.AddConformer(conf)
    for idx, sub in enumerate(("pl3", "2", "2", "2")):
        mol.GetAtomWithIdx(idx).SetProp("_tmol_source_subtype", sub)

    bond = mol.GetBondBetweenAtoms(0, 1)
    assert bond.GetBondType() == Chem.BondType.SINGLE
    assignments = [
        AtomTypeAssignment("N1", "Nad3", "N", 0),
        AtomTypeAssignment("N2", "Nim", "N", 1),
        AtomTypeAssignment("C1", "CD", "C", 2),
        AtomTypeAssignment("C2", "CD", "C", 3),
    ]
    _correct_conjugated_single_bond_orders(
        assignments, mol, _build_rosetta_typing_state(mol)
    )
    assert bond.GetBondType() == Chem.BondType.DOUBLE

    if not twisted_coords:
        biaryl = Chem.MolFromSmiles("c1ccccc1-c2ccccc2")
        pivot = next(
            b
            for b in biaryl.GetBonds()
            if not b.GetIsAromatic()
            and b.GetBeginAtom().GetIsAromatic()
            and b.GetEndAtom().GetIsAromatic()
        )
        assert pivot.GetBondType() == Chem.BondType.SINGLE
        _correct_conjugated_single_bond_orders(
            [
                AtomTypeAssignment("CR1", "CR", "C", pivot.GetBeginAtomIdx()),
                AtomTypeAssignment("CR2", "CR", "C", pivot.GetEndAtomIdx()),
            ],
            biaryl,
            _build_rosetta_typing_state(biaryl),
        )
        assert pivot.GetBondType() == Chem.BondType.SINGLE


def test_sanitize_tolerant_and_residue_builder_bond_orders() -> None:
    """Tolerant sanitization, large-ring bond flags, and benzamide pivot/amide bond orders."""
    # Non-ring aromatic placeholder clears stale aromatic flag.
    rw = Chem.RWMol(Chem.MolFromSmiles("CC"))
    b = rw.GetBondBetweenAtoms(0, 1)
    b.SetBondType(Chem.BondType.AROMATIC)
    b.SetIsAromatic(True)
    rw.GetAtomWithIdx(0).SetIsAromatic(True)
    rw.GetAtomWithIdx(1).SetIsAromatic(True)
    mol_cc = rw.GetMol()
    _sanitize_tolerant(mol_cc)
    assert not mol_cc.GetBondBetweenAtoms(0, 1).GetIsAromatic()

    # Existing C=O double bond is preserved unchanged.
    mol_co = Chem.MolFromSmiles("CC=O")
    co_bond = next(
        b
        for b in mol_co.GetBonds()
        if {b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()} == {6, 8}
    )
    assert co_bond.GetBondType() == Chem.BondType.DOUBLE
    _sanitize_tolerant(mol_co)
    assert co_bond.GetBondType() == Chem.BondType.DOUBLE

    # Large-ring bonds are not flagged as small-ring in the residue type.
    ring9 = Chem.MolFromSmiles("C1CCCCCCCC1")
    rt_ring = _build_residue_type(
        ring9,
        "LG1",
        [
            AtomTypeAssignment(f"C{i + 1}", "CS3", "C", i)
            for i in range(ring9.GetNumAtoms())
        ],
        typing_state=_build_rosetta_typing_state(ring9),
    )
    assert all(not bond[3] for bond in rt_ring.bonds)

    # Benzamide: aryl-carbonyl pivot stays SINGLE; amide C-N is written as AROMATIC.
    benz = Chem.AddHs(Chem.MolFromSmiles("NC(=O)c1ccccc1"))
    atom_types, state = _assign_tmol_atom_types(benz, return_state=True)
    rt_benz = _build_residue_type(benz, "LG1", atom_types, typing_state=state)
    by_name = {a.atom_name: a for a in atom_types}
    bonds = {frozenset(bond[:2]): bond[2] for bond in rt_benz.bonds}
    cdp = next(n for n, a in by_name.items() if a.atom_type == "CDp")
    nad = next(n for n, a in by_name.items() if a.atom_type in ("Nad", "Nad3"))
    ring = [
        n
        for n, a in by_name.items()
        if a.atom_type == "CR" and frozenset((n, cdp)) in bonds
    ]
    assert len(ring) == 1 and bonds[frozenset((ring[0], cdp))] == "SINGLE"
    assert bonds[frozenset((cdp, nad))] == "AROMATIC"
